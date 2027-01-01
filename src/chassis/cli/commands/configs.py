"""Config and API Role command groups."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from chassis.cli.common import (
    _compile_quiet,
    _emit,
    _load_enabled_config,
    _parse_key_value_items,
    _parse_kv_quant,
    _pin_role,
    _print_table,
    _resolve_companion_path,
    _resolve_gpu_bindings,
    _unpin_roles,
    _validate_config_id_collision,
)
from chassis.core.config_store import ConfigStore
from chassis.core.models import ConfigPlacement, ConfigRuntime, RunConfig
from chassis.core.workspace import Workspace
from chassis.engines.registry import build_registry
from chassis.library.artifacts import ArtifactRegistry

config_app = typer.Typer(help="Manage runnable model configs.", no_args_is_help=True)
role_app = typer.Typer(help="Manage API Roles (stable launchable model endpoints).", no_args_is_help=True)

def _daemon_request(ws, method, path, body=None):
    import chassis.cli.main as _cli_main
    return _cli_main._try_daemon_request(ws, method, path, json_body=body)

def _daemon_validate(ws, as_json, key, ident):
    reached, sc, payload = _daemon_request(ws, "POST", "/api/v1/router/apply", {})
    if reached and not (200 <= sc < 300):
        _daemon_fail(as_json, key, ident, sc, payload)
    if reached and isinstance(payload, dict) and payload.get("validated") is False:
        _daemon_fail(as_json, key, ident, sc, payload)
    return reached

def _daemon_fail(as_json, key, ident, status, payload):
    detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
    msg = f"Daemon error ({status}): {detail}"
    _emit({key: ident, "error": msg}, as_json, msg)
    raise typer.Exit(code=1)

def _try_daemon_config(ws, cfg, *, is_new):
    if is_new:
        return _daemon_request(ws, "POST", "/api/v1/configs", cfg.model_dump(mode="json"))
    return _daemon_request(ws, "PUT", f"/api/v1/configs/{cfg.config_id}", cfg.model_dump(mode="json"))

def _build_role(store, role_id, config_id, *, label=None, color=None, desc=None):
    from chassis.core.models import DEFAULT_ROLE_PALETTE, ApiRole
    roles = store.load_roles()
    existing = roles.get(role_id)
    if existing is None:
        default_color = DEFAULT_ROLE_PALETTE[len(roles.roles) % len(DEFAULT_ROLE_PALETTE)]
        return ApiRole(id=role_id, label=label or role_id.replace("_", " ").replace("-", " ").title(), color=color or default_color, desc=desc or "", config_id=config_id)
    return existing.model_copy(update={**({"label": label} if label is not None else {}), **({"color": color} if color is not None else {}), **({"desc": desc} if desc is not None else {}), "config_id": config_id})

@config_app.command("create")
def config_create(
    config_id: Annotated[str, typer.Argument()],
    artifact: Annotated[str | None, typer.Option("--artifact")] = None,
    engine: Annotated[str | None, typer.Option("--engine")] = None,
    display_name: Annotated[str | None, typer.Option("--display-name")] = None,
    n_ctx: Annotated[int, typer.Option("--n-ctx")] = 8192,
    parallel: Annotated[int, typer.Option("--parallel")] = 1,
    kv_quant: Annotated[str | None, typer.Option("--kv-quant", help="KV cache quant for both K and V (e.g. sjkvarn4) or K:V pair (e.g. q8_0:q4_0).")] = None,
    kv_k: Annotated[str | None, typer.Option("--kv-k", help="KV cache quant for K (overrides --kv-quant).")] = None,
    kv_v: Annotated[str | None, typer.Option("--kv-v", help="KV cache quant for V (overrides --kv-quant).")] = None,
    drafter: Annotated[Path | None, typer.Option("--drafter", help="Path to a speculative/DFlash draft model GGUF; enables drafter automatically.")] = None,
    mmproj: Annotated[Path | None, typer.Option("--mmproj", help="Path to a vision/multimodal projector file.")] = None,
    chat_template: Annotated[str | None, typer.Option("--chat-template", help="Registered chat template ID to attach to this config.")] = None,
    abliteration: Annotated[str | None, typer.Option("--abliteration", help="Path to an abliteration/decensor/control-vector GGUF, or 'auto' for llamAmpere --decensor auto.")] = None,
    abliteration_mode: Annotated[str, typer.Option("--abliteration-mode", help="Abliteration mode: auto, decensor, or control_vector.")] = "auto",
    abliteration_scale: Annotated[float | None, typer.Option("--abliteration-scale", help="Optional abliteration strength/scale (-5.0 to 5.0).")] = None,
    engine_override: Annotated[list[str] | None, typer.Option("--engine-override", "--override", help="Repeatable KEY=VALUE engine config override (e.g. spec_type=draft-dflash).")] = None,
    extra_arg: Annotated[list[str] | None, typer.Option("--extra-arg", help="Repeatable raw CLI argument passed to the engine.")] = None,
    extra_env: Annotated[list[str] | None, typer.Option("--extra-env", help="Repeatable KEY=VALUE environment variable for the worker.")] = None,
    offload_strategy: Annotated[str | None, typer.Option("--offload-strategy", help="Placement offload strategy (e.g. vram_only, moe_ram_offload).")] = None,
    reasoning_mode: Annotated[str | None, typer.Option("--reasoning-mode", help="Reasoning mode (off, low, medium, high).")] = None,
    sandbox: Annotated[str | None, typer.Option("--sandbox")] = None,
    gpu: Annotated[list[str] | None, typer.Option("--gpu")] = None,
    tag: Annotated[list[str] | None, typer.Option("--tag", help="Repeatable user-defined tag.")] = None,
    no_default_tags: Annotated[bool, typer.Option("--no-default-tags", help="Do not inherit default tags from the model family.")] = False,
    expose_in_api: Annotated[bool, typer.Option("--expose-in-api/--no-expose-in-api")] = False,
    power_profile: Annotated[str | None, typer.Option("--power-profile")] = None,
    role: Annotated[str | None, typer.Option("--role", help="Also pin this API role to the new config.")] = None,
    allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False,
    validate: Annotated[bool, typer.Option("--validate")] = False,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    import chassis.cli.main as _cli_main
    from chassis.core.models import KvQuant as _KV
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    settings = store.load_settings()
    hw = store.load_hardware() or _cli_main.probe_hardware(settings)
    if (err := _validate_config_id_collision(store, config_id)):
        _emit({"config_id": config_id, "error": err}, as_json, err)
        raise typer.Exit(code=1)
    try:
        gpu_bindings = _resolve_gpu_bindings(hw, gpu)
        k_val, v_val = _parse_kv_quant(kv_quant, kv_k, kv_v)
        drafter_str = _resolve_companion_path(drafter, flag_name="--drafter")
        mmproj_str = _resolve_companion_path(mmproj, flag_name="--mmproj")
        abliteration_str = (
            "auto"
            if abliteration == "auto"
            else _resolve_companion_path(Path(abliteration), flag_name="--abliteration")
            if abliteration is not None
            else None
        )
        overrides = _parse_key_value_items(engine_override, flag_name="--engine-override", coerce=True)
        env_map = _parse_key_value_items(extra_env, flag_name="--extra-env", coerce=False)
    except ValueError as exc:
        _emit({"config_id": config_id, "error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    placement_kwargs: dict[str, Any] = {"gpus": gpu_bindings}
    if offload_strategy:
        placement_kwargs['offload_strategy'] = offload_strategy
    from chassis.core.models import normalize_tags

    if tag:
        initial_tags = normalize_tags(tag)
    elif no_default_tags or not artifact:
        initial_tags = []
    else:
        from chassis.library.families import resolve_default_tags_for_artifact

        initial_tags = resolve_default_tags_for_artifact(
            store, ArtifactRegistry(ws, store).list_artifacts(), artifact
        )
    try:
        cfg_kwargs: dict[str, Any] = {
            "config_id": config_id, "display_name": display_name or config_id,
            "artifact_id": artifact or "unknown", "engine_component": engine or "llama.cpp:baseline",
            "sandbox_profile": sandbox or settings.sandbox_default,
            "tags": initial_tags, "expose_in_api": expose_in_api, "power_profile": power_profile,
            "placement": ConfigPlacement(**placement_kwargs),
            "runtime": ConfigRuntime(n_ctx=n_ctx, parallel=parallel, kv_quant=_KV(k=k_val, v=v_val),
                chat_template_id=chat_template,
                enable_drafter=bool(drafter_str), drafter_path=drafter_str, mmproj_path=mmproj_str,
                enable_abliteration=bool(abliteration_str), abliteration_path=abliteration_str,
                abliteration_mode=abliteration_mode, abliteration_scale=abliteration_scale,
                extra_args=list(extra_arg or []), engine_config_overrides=overrides, extra_env=env_map),
        }
        if reasoning_mode:
            cfg_kwargs['reasoning_mode'] = reasoning_mode
        cfg = RunConfig(**cfg_kwargs)
    except Exception as exc:
        _emit({"config_id": config_id, "error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    reached, sc, payload = _try_daemon_config(ws, cfg, is_new=True)
    if reached:
        if not (200 <= sc < 300):
            _daemon_fail(as_json, "config_id", config_id, sc, payload)
        if role:
            r = _build_role(store, role, config_id)
            rr, rsc, rpay = _daemon_request(ws, "PUT", f"/api/v1/roles/{role}", r.model_dump(mode="json"))
            if rr and not (200 <= rsc < 300):
                _daemon_fail(as_json, "role_id", role, rsc, rpay)
            if not rr:
                _pin_role(store, role, config_id)
        if validate:
            _daemon_validate(ws, as_json, "config_id", config_id)
        _emit({"config_id": config_id, "path": str(store.config_path(config_id)), "artifact_id": cfg.artifact_id, "engine_component": cfg.engine_component, "runtime": cfg.runtime.model_dump(mode="json"), "validated": True, "validation_error": None, "gpus": [b.model_dump(mode="json") for b in gpu_bindings], "warnings": [], "llama_swap_yaml": str(ws.llama_swap_yaml), **({"role": role} if role else {})}, as_json, f"Config {config_id} created")
        return
    path = store.save_config(cfg)
    if role:
        _pin_role(store, role, config_id)
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    if validate and not validated:
        _emit({"config_id": config_id, "path": str(path), "validated": False, "error": validation_error, "gpus": [b.model_dump(mode="json") for b in gpu_bindings], "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Validation failed: {validation_error}")
        raise typer.Exit(code=1)
    _emit({"config_id": config_id, "path": str(path), "artifact_id": cfg.artifact_id, "engine_component": cfg.engine_component, "runtime": cfg.runtime.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "gpus": [b.model_dump(mode="json") for b in gpu_bindings], "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml), **({"role": role} if role else {})}, as_json, f"Config {config_id} created")

@config_app.command("configure")
def config_configure(
    config_id: Annotated[str, typer.Argument()],
    artifact: Annotated[str | None, typer.Option("--artifact")] = None,
    engine: Annotated[str | None, typer.Option("--engine")] = None,
    display_name: Annotated[str | None, typer.Option("--display-name")] = None,
    n_ctx: Annotated[int | None, typer.Option("--n-ctx")] = None,
    parallel: Annotated[int | None, typer.Option("--parallel")] = None,
    kv_quant: Annotated[str | None, typer.Option("--kv-quant")] = None,
    kv_k: Annotated[str | None, typer.Option("--kv-k")] = None,
    kv_v: Annotated[str | None, typer.Option("--kv-v")] = None,
    drafter: Annotated[Path | None, typer.Option("--drafter")] = None,
    no_drafter: Annotated[bool, typer.Option("--no-drafter", help="Disable and clear drafter_path on this config.")] = False,
    mmproj: Annotated[Path | None, typer.Option("--mmproj")] = None,
    chat_template: Annotated[str | None, typer.Option("--chat-template", help="Registered chat template ID to attach to this config.")] = None,
    no_chat_template: Annotated[bool, typer.Option("--no-chat-template", help="Clear chat_template_id on this config (revert to model native).")] = False,
    abliteration: Annotated[str | None, typer.Option("--abliteration", help="Path to an abliteration/decensor/control-vector GGUF, or 'auto'.")] = None,
    no_abliteration: Annotated[bool, typer.Option("--no-abliteration", help="Disable and clear abliteration settings on this config.")] = False,
    abliteration_mode: Annotated[str | None, typer.Option("--abliteration-mode", help="Abliteration mode: auto, decensor, or control_vector.")] = None,
    abliteration_scale: Annotated[float | None, typer.Option("--abliteration-scale", help="Optional abliteration strength/scale (-5.0 to 5.0).")] = None,
    engine_override: Annotated[list[str] | None, typer.Option("--engine-override", "--override", help="Repeatable KEY=VALUE override (use KEY=null to remove).")] = None,
    extra_arg: Annotated[list[str] | None, typer.Option("--extra-arg", help="Replace extra_args with these repeatable raw CLI arguments.")] = None,
    extra_env: Annotated[list[str] | None, typer.Option("--extra-env", help="Repeatable KEY=VALUE worker env override.")] = None,
    offload_strategy: Annotated[str | None, typer.Option("--offload-strategy")] = None,
    reasoning_mode: Annotated[str | None, typer.Option("--reasoning-mode")] = None,
    sandbox: Annotated[str | None, typer.Option("--sandbox")] = None,
    gpu: Annotated[list[str] | None, typer.Option("--gpu")] = None,
    tag: Annotated[list[str] | None, typer.Option("--tag", help="Replace all tags with these repeatable values.")] = None,
    add_tag: Annotated[list[str] | None, typer.Option("--add-tag", help="Repeatable tag to add.")] = None,
    remove_tag: Annotated[list[str] | None, typer.Option("--remove-tag", help="Repeatable tag to remove.")] = None,
    expose_in_api: Annotated[bool | None, typer.Option("--expose-in-api/--no-expose-in-api")] = None,
    power_profile: Annotated[str | None, typer.Option("--power-profile")] = None,
    allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False,
    validate: Annotated[bool, typer.Option("--validate")] = False,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    import chassis.cli.main as _cli_main
    from chassis.core.models import KvQuant as _KV
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    settings = store.load_settings()
    hw = store.load_hardware() or _cli_main.probe_hardware(settings)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found")
        raise typer.Exit(code=1)
    try:
        if gpu is not None:
            cfg.placement.gpus = _resolve_gpu_bindings(hw, gpu)
        if offload_strategy is not None:
            cfg.placement.offload_strategy = offload_strategy
        if artifact is not None:
            cfg.artifact_id = artifact
        if engine is not None:
            cfg.engine_component = engine
        if display_name is not None:
            cfg.display_name = display_name
        if sandbox is not None:
            cfg.sandbox_profile = sandbox
        if reasoning_mode is not None:
            cfg.reasoning_mode = reasoning_mode
        if n_ctx is not None:
            cfg.runtime.n_ctx = n_ctx
        if parallel is not None:
            cfg.runtime.parallel = parallel
        if kv_quant is not None or kv_k is not None or kv_v is not None:
            k_val, v_val = _parse_kv_quant(kv_quant, kv_k, kv_v, default_k=cfg.runtime.kv_quant.k, default_v=cfg.runtime.kv_quant.v)
            cfg.runtime.kv_quant = _KV(k=k_val, v=v_val)
        if drafter is not None and no_drafter:
            raise ValueError('Cannot pass both --drafter and --no-drafter')
        if no_drafter:
            cfg.runtime.enable_drafter = False
            cfg.runtime.drafter_path = None
        elif drafter is not None:
            cfg.runtime.drafter_path = _resolve_companion_path(drafter, flag_name='--drafter')
            cfg.runtime.enable_drafter = True
        if mmproj is not None:
            cfg.runtime.mmproj_path = _resolve_companion_path(mmproj, flag_name='--mmproj')
        if chat_template is not None and no_chat_template:
            raise ValueError("Cannot pass both --chat-template and --no-chat-template")
        if no_chat_template:
            cfg.runtime.chat_template_id = None
        elif chat_template is not None:
            cfg.runtime.chat_template_id = chat_template.strip() or None
        if abliteration is not None and no_abliteration:
            raise ValueError("Cannot pass both --abliteration and --no-abliteration")
        if no_abliteration:
            cfg.runtime.enable_abliteration = False
            cfg.runtime.abliteration_path = None
            cfg.runtime.abliteration_scale = None
        elif abliteration is not None:
            cfg.runtime.abliteration_path = (
                "auto"
                if abliteration == "auto"
                else _resolve_companion_path(Path(abliteration), flag_name="--abliteration")
            )
            cfg.runtime.enable_abliteration = True
        if abliteration_mode is not None:
            cfg.runtime.abliteration_mode = abliteration_mode
        if abliteration_scale is not None:
            cfg.runtime.abliteration_scale = abliteration_scale
        if engine_override is not None:
            for k, v in _parse_key_value_items(engine_override, flag_name="--engine-override", coerce=True).items():
                if v is None:
                    cfg.runtime.engine_config_overrides.pop(k, None)
                else:
                    cfg.runtime.engine_config_overrides[k] = v
        if extra_arg is not None:
            cfg.runtime.extra_args = list(extra_arg)
        if extra_env is not None:
            cfg.runtime.extra_env.update(_parse_key_value_items(extra_env, flag_name='--extra-env', coerce=False))
        from chassis.core.models import normalize_tags

        if tag is not None:
            cfg.tags = normalize_tags(tag)
        if add_tag:
            cfg.tags = normalize_tags([*cfg.tags, *add_tag])
        if remove_tag:
            remove_lower = {tg.strip().lower() for tg in remove_tag if tg.strip()}
            cfg.tags = [tg for tg in cfg.tags if tg.lower() not in remove_lower]
        if expose_in_api is not None:
            cfg.expose_in_api = expose_in_api
        if power_profile is not None:
            cfg.power_profile = power_profile
        # Re-validate mutated fields (models do not enable validate_assignment)
        cfg = RunConfig.model_validate(cfg.model_dump())
    except ValueError as exc:
        _emit({"config_id": config_id, "error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    reached, sc, payload = _try_daemon_config(ws, cfg, is_new=False)
    if reached:
        if not (200 <= sc < 300):
            _daemon_fail(as_json, "config_id", config_id, sc, payload)
        if validate:
            _daemon_validate(ws, as_json, "config_id", config_id)
        _emit({"config_id": config_id, "path": str(store.config_path(config_id)), "artifact_id": cfg.artifact_id, "engine_component": cfg.engine_component, "runtime": cfg.runtime.model_dump(mode="json"), "placement": cfg.placement.model_dump(mode="json"), "validated": True, "validation_error": None, "warnings": [], "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Config {config_id} configured")
        return
    path = store.save_config(cfg)
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    if validate and not validated:
        _emit({"config_id": config_id, "path": str(path), "runtime": cfg.runtime.model_dump(mode="json"), "validated": False, "error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Validation failed: {validation_error}")
        raise typer.Exit(code=1)
    _emit({"config_id": config_id, "path": str(path), "artifact_id": cfg.artifact_id, "engine_component": cfg.engine_component, "runtime": cfg.runtime.model_dump(mode="json"), "placement": cfg.placement.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Config {config_id} configured")

@config_app.command("placement")
def config_placement(config_id: Annotated[str, typer.Argument()], gpu: Annotated[list[str], typer.Option("--gpu")] = ..., validate: Annotated[bool, typer.Option("--validate")] = False, allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    import chassis.cli.main as _cli_main
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    settings = store.load_settings()
    hw = store.load_hardware() or _cli_main.probe_hardware(settings)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found")
        raise typer.Exit(code=1)
    try:
        bindings = _resolve_gpu_bindings(hw, gpu)
    except ValueError as exc:
        _emit({"config_id": config_id, "error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    cfg.placement.gpus = bindings
    reached, sc, payload = _try_daemon_config(ws, cfg, is_new=False)
    if reached:
        if not (200 <= sc < 300):
            _daemon_fail(as_json, "config_id", config_id, sc, payload)
        if validate:
            _daemon_validate(ws, as_json, "config_id", config_id)
        _emit({"config_id": config_id, "path": str(store.config_path(config_id)), "placement": cfg.placement.model_dump(mode="json"), "gpus": [b.model_dump(mode="json") for b in bindings], "validated": True, "validation_error": None, "warnings": [], "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Config {config_id} placement updated")
        return
    path = store.save_config(cfg)
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    if validate and not validated:
        _emit({"config_id": config_id, "path": str(path), "placement": cfg.placement.model_dump(mode="json"), "validated": False, "error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Validation failed: {validation_error}")
        raise typer.Exit(code=1)
    _emit({"config_id": config_id, "path": str(path), "placement": cfg.placement.model_dump(mode="json"), "gpus": [b.model_dump(mode="json") for b in bindings], "validated": validated, "validation_error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Config {config_id} placement updated")

@config_app.command("list")
def config_list(tag: Annotated[str | None, typer.Option("--tag", help="Filter by tag")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    configs = store.list_configs()
    if tag is not None:
        tag_lower = tag.strip().lower()
        configs = [c for c in configs if any(t.lower() == tag_lower for t in c.tags)]
    if as_json:
        typer.echo(json.dumps([c.model_dump(mode="json") for c in configs], indent=2))
        return
    if not configs:
        typer.echo("No configs configured.")
        return
    quant_by_id: dict[str, str] = {}
    try:
        for art in ArtifactRegistry(ws, store).list_artifacts():
            quant_by_id[art.artifact_id] = art.quant or '-'
    except Exception:
        pass
    roles = store.load_roles()
    rows = []
    for c in configs:
        rows.append([c.config_id, c.engine_component, quant_by_id.get(c.artifact_id, "-"), ", ".join(b.pool for b in c.placement.gpus) or "-", str(c.runtime.n_ctx), ", ".join(c.tags) or "-", ", ".join(r.id for r in roles.roles_for_config(c.config_id)) or "-", "disabled" if not c.enabled else c.status])
    _print_table(["CONFIG_ID", "ENGINE", "QUANT", "GPUS", "CTX", "TAGS", "ROLES", "STATUS"], rows)

@config_app.command("show")
def config_show(config_id: Annotated[str, typer.Argument()], launch_spec: Annotated[bool, typer.Option("--launch-spec", help="Render resolved engine argv and env without starting a worker")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    import chassis.cli.main as _cli_main
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found")
        raise typer.Exit(code=1)
    if not launch_spec:
        typer.echo(json.dumps(cfg.model_dump(mode="json"), indent=2))
        return
    eng_reg = build_registry(ws)
    art_reg = ArtifactRegistry(ws, store, engine_registry=eng_reg)
    art = next((a for a in art_reg.list_artifacts() if a.artifact_id == cfg.artifact_id), None)
    if art is None:
        _emit({"config_id": config_id, "error": f"Artifact {cfg.artifact_id!r} not found in library"}, as_json, f"Artifact {cfg.artifact_id!r} not found")
        raise typer.Exit(code=1)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())
    adapter = eng_reg.get(cfg.engine_component)
    lock = store.load_upstream_lock()
    try:
        bin_path = ws.resolve_component_binary(lock, cfg.engine_component)
    except Exception:
        bin_path = None
    from chassis.library.loras import LoraRegistry
    from chassis.library.templates import ChatTemplateRegistry
    from chassis.worker.supervisor import resolve_config_launch_assets

    try:
        template_path, lora_paths, mmproj_path = resolve_config_launch_assets(
            cfg,
            art,
            config_store=store,
            template_registry=ChatTemplateRegistry(ws),
            lora_registry=LoraRegistry(ws),
        )
    except FileNotFoundError as exc:
        _emit({"config_id": config_id, "error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    if mmproj_path is not None and not art.mmproj_path:
        art = art.model_copy(update={"mmproj_path": str(mmproj_path)})
    spec = adapter.build_launch_spec(config=cfg, artifact=art, binary_path=bin_path or Path(f"<{cfg.engine_component}-binary>"), hw=hw, port=18080, synth_dir=ws.run_dir / "preview", template_path=template_path, lora_paths=lora_paths)
    typer.echo(json.dumps({"config_id": config_id, "engine_component": cfg.engine_component, "artifact_id": cfg.artifact_id, "artifact_path": art.path, "binary_path": str(bin_path) if bin_path else None, "argv": spec.argv, "env_overrides": spec.env_overrides, "synthesized_files": list(spec.synthesized_files.keys())}, indent=2))

@config_app.command("delete")
def config_delete(config_id: Annotated[str, typer.Argument()], validate: Annotated[bool, typer.Option("--validate")] = False, allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    reached, sc, payload = _daemon_request(ws, "DELETE", f"/api/v1/configs/{config_id}")
    if reached:
        if sc == 404:
            _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found")
            raise typer.Exit(code=1)
        if not (200 <= sc < 300):
            _daemon_fail(as_json, "config_id", config_id, sc, payload)
        if validate:
            _daemon_validate(ws, as_json, "config_id", config_id)
        _emit({"config_id": config_id, "deleted": True, "unpinned_roles": payload.get("unpinned_roles", []) if isinstance(payload, dict) else [], "validated": True, "validation_error": None, "warnings": []}, as_json, f"Config {config_id} deleted")
        return
    if not store.delete_config(config_id):
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found")
        raise typer.Exit(code=1)
    unpinned = _unpin_roles(store, config_id)
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    _emit({"config_id": config_id, "deleted": True, "unpinned_roles": unpinned, "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"Config {config_id} deleted")
    if validate and (not validated):
        raise typer.Exit(code=1)

def _config_set_enabled(config_id: str, enabled: bool, *, validate: bool, allow_system_llama_swap: bool, chassis_home: Path | None, as_json: bool) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found")
        raise typer.Exit(code=1)
    cfg.enabled = enabled
    if not enabled:
        cfg.status = 'disabled'
    elif cfg.status == "disabled":
        cfg.status = 'ready' if cfg.placement.calibrated_capacities_mib else 'uncalibrated'
    pinned_roles: list[str] = []
    if not enabled:
        try:
            _rr, _rsc, _rpay = _daemon_request(ws, "GET", "/api/v1/roles")
            if _rr and 200 <= _rsc < 300 and isinstance(_rpay, dict):
                _roles = _rpay.get("roles") or []
                pinned_roles = [r["id"] for r in _roles if isinstance(r, dict) and r.get("config_id") == config_id]
            else:
                pinned_roles = [r.id for r in store.load_roles().roles_for_config(config_id)]
        except Exception:
            pinned_roles = [r.id for r in store.load_roles().roles_for_config(config_id)]
    reached, sc, payload = _try_daemon_config(ws, cfg, is_new=False)
    if reached:
        if not (200 <= sc < 300):
            _daemon_fail(as_json, "config_id", config_id, sc, payload)
        if validate:
            _daemon_validate(ws, as_json, "config_id", config_id)
        _emit({"config_id": config_id, "enabled": cfg.enabled, "status": cfg.status, "unpinned_roles": pinned_roles if not enabled else [], "validated": True, "validation_error": None, "warnings": []}, as_json, f"Config {config_id} {'enabled' if enabled else 'disabled'}")
        return
    store.save_config(cfg)
    unpinned = _unpin_roles(store, config_id) if not enabled else []
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    _emit({"config_id": config_id, "enabled": cfg.enabled, "status": cfg.status, "unpinned_roles": unpinned, "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"Config {config_id} {'enabled' if enabled else 'disabled'}")
    if validate and (not validated):
        raise typer.Exit(code=1)

@config_app.command("enable")
def config_enable(config_id: Annotated[str, typer.Argument()], validate: Annotated[bool, typer.Option("--validate")] = False, allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    _config_set_enabled(config_id, True, validate=validate, allow_system_llama_swap=allow_system_llama_swap, chassis_home=chassis_home, as_json=as_json)

@config_app.command("disable")
def config_disable(config_id: Annotated[str, typer.Argument()], validate: Annotated[bool, typer.Option("--validate")] = False, allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    _config_set_enabled(config_id, False, validate=validate, allow_system_llama_swap=allow_system_llama_swap, chassis_home=chassis_home, as_json=as_json)

@role_app.command("list")
def role_list(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    roles = store.load_roles()
    if as_json:
        typer.echo(json.dumps(roles.model_dump(mode="json"), indent=2))
        return
    by_id = {c.config_id: c for c in store.list_configs()}
    rows = []
    for r in roles.roles:
        c = by_id.get(r.config_id) if r.config_id else None
        rows.append([r.id, r.label, r.config_id or "-", c.engine_component if c else "-", "unpinned" if not r.config_id else ("disabled" if c and not c.enabled else (c.status if c else "dangling"))])
    _print_table(["ROLE_ID", "LABEL", "CONFIG_ID", "ENGINE", "STATUS"], rows)

@role_app.command("create")
def role_create(role_id: Annotated[str, typer.Argument()], label: Annotated[str | None, typer.Option("--label")] = None, color: Annotated[str | None, typer.Option("--color")] = None, desc: Annotated[str | None, typer.Option("--desc")] = None, config: Annotated[str | None, typer.Option("--config")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    if store.load_roles().get(role_id):
        _emit({"role_id": role_id, "error": f"Role {role_id!r} already exists"}, as_json, f"Role {role_id!r} already exists")
        raise typer.Exit(code=1)
    if store.load_config(role_id):
        _emit({"role_id": role_id, "error": f"Role ID {role_id!r} collides with an existing config_id"}, as_json, f"Role ID {role_id!r} collides with an existing config_id")
        raise typer.Exit(code=1)
    if config is not None and not _load_enabled_config(store, config):
        _emit({"role_id": role_id, "error": f"Config {config!r} does not exist or is disabled"}, as_json, f"Config {config!r} does not exist or is disabled")
        raise typer.Exit(code=1)
    try:
        role_obj = _build_role(store, role_id, config, label=label, color=color, desc=desc)
    except Exception as exc:
        _emit({"role_id": role_id, "error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    reached, sc, payload = _daemon_request(ws, "POST", "/api/v1/roles", role_obj.model_dump(mode="json"))
    if reached:
        if not (200 <= sc < 300):
            _daemon_fail(as_json, "role_id", role_id, sc, payload)
        _emit({"role_id": role_id, "role": role_obj.model_dump(mode="json"), "validated": True, "validation_error": None, "warnings": []}, as_json, f"Role {role_id} created")
        return
    try:
        role = _pin_role(store, role_id, config, label=label, color=color, desc=desc)
    except Exception as exc:
        _emit({"role_id": role_id, "error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    validated, validation_error, warnings = _compile_quiet(ws, store)
    _emit({"role_id": role_id, "role": role.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"Role {role_id} created")

@role_app.command("set")
def role_set(role_id: Annotated[str, typer.Argument()], config_id: Annotated[str, typer.Argument()], label: Annotated[str | None, typer.Option("--label")] = None, color: Annotated[str | None, typer.Option("--color")] = None, desc: Annotated[str | None, typer.Option("--desc")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    if store.load_config(role_id):
        _emit({"role_id": role_id, "error": f"Role ID {role_id!r} collides with an existing config_id"}, as_json, f"Role ID {role_id!r} collides with an existing config_id")
        raise typer.Exit(code=1)
    if not _load_enabled_config(store, config_id):
        _emit({"role_id": role_id, "error": f"Config {config_id!r} does not exist or is disabled"}, as_json, f"Config {config_id!r} does not exist or is disabled")
        raise typer.Exit(code=1)
    try:
        role_obj = _build_role(store, role_id, config_id, label=label, color=color, desc=desc)
    except Exception as exc:
        _emit({"role_id": role_id, "error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    reached, sc, payload = _daemon_request(ws, "PUT", f"/api/v1/roles/{role_id}", role_obj.model_dump(mode="json"))
    if reached:
        if not (200 <= sc < 300):
            _daemon_fail(as_json, "role_id", role_id, sc, payload)
        _emit({"role_id": role_id, "config_id": config_id, "role": role_obj.model_dump(mode="json"), "validated": True, "validation_error": None, "warnings": []}, as_json, f"{role_id} -> {config_id}")
        return
    try:
        role = _pin_role(store, role_id, config_id, label=label, color=color, desc=desc)
    except Exception as exc:
        _emit({"role_id": role_id, "error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    validated, validation_error, warnings = _compile_quiet(ws, store)
    _emit({"role_id": role_id, "config_id": config_id, "role": role.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"{role_id} -> {config_id}")

@role_app.command("unset")
def role_unset(role_id: Annotated[str, typer.Argument()], chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    if not store.load_roles().get(role_id):
        _emit({"role_id": role_id, "error": f"Role {role_id!r} not found"}, as_json, f"Role {role_id!r} not found")
        raise typer.Exit(code=1)
    role_obj = _build_role(store, role_id, None)
    reached, sc, payload = _daemon_request(ws, "PUT", f"/api/v1/roles/{role_id}", role_obj.model_dump(mode="json"))
    if reached:
        if not (200 <= sc < 300):
            _daemon_fail(as_json, "role_id", role_id, sc, payload)
        _emit({"role_id": role_id, "config_id": None, "role": role_obj.model_dump(mode="json"), "validated": True, "validation_error": None, "warnings": []}, as_json, f"{role_id} unpinned")
        return
    role = _pin_role(store, role_id, None)
    validated, validation_error, warnings = _compile_quiet(ws, store)
    _emit({"role_id": role_id, "config_id": None, "role": role.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"{role_id} unpinned")

@role_app.command("delete")
def role_delete(role_id: Annotated[str, typer.Argument()], chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    reached, sc, payload = _daemon_request(ws, "DELETE", f"/api/v1/roles/{role_id}")
    if reached:
        if sc == 404:
            _emit({"role_id": role_id, "error": f"Role {role_id!r} not found"}, as_json, f"Role {role_id!r} not found")
            raise typer.Exit(code=1)
        if not (200 <= sc < 300):
            _daemon_fail(as_json, "role_id", role_id, sc, payload)
        _emit({"role_id": role_id, "deleted": True, "validated": True, "validation_error": None, "warnings": []}, as_json, f"Role {role_id} deleted")
        return
    roles = store.load_roles()
    if not roles.remove(role_id):
        _emit({"role_id": role_id, "error": f"Role {role_id!r} not found"}, as_json, f"Role {role_id!r} not found")
        raise typer.Exit(code=1)
    store.save_roles(roles)
    validated, validation_error, warnings = _compile_quiet(ws, store)
    _emit({"role_id": role_id, "deleted": True, "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"Role {role_id} deleted")
