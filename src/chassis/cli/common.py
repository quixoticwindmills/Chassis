"""Shared CLI helpers used across command groups."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import typer

from chassis import __version__
from chassis.core.config_store import ConfigStore
from chassis.core.models import ApiRole, ConfigGpuBinding, RunConfig
from chassis.core.network import connect_host_for_bind, format_http_url
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import (
    Workspace,
    check_git_confinement_warnings,
    default_chassis_home,
    detect_git_repo_root,
)


def _build_env_info(ws: Workspace) -> dict[str, Any]:
    confined = ws.confined_env({})
    lock = ConfigStore(ws).load_upstream_lock()
    provisioned: dict[str, Any] = {}
    for component_id, c in lock.components.items():
        try:
            resolved: Path | None = ws.resolve_component_binary(lock, component_id)
        except Exception:
            resolved = None
        provisioned[component_id] = {
            "active_version": c.active_version,
            "local_binary": c.local_binary,
            "resolved_binary": str(resolved) if resolved else None,
        }
    repo = detect_git_repo_root(ws.root)
    return {
        "version": __version__,
        "chassis_home": str(ws.root),
        "resolution_source": ws.resolution_source,
        "default_chassis_home": str(default_chassis_home()),
        "git_repo_root": str(repo) if repo else None,
        "git_warnings": check_git_confinement_warnings(ws.root),
        "confined_env": {
            key: confined[key]
            for key in (
                "CHASSIS_HOME",
                "UV_PYTHON_INSTALL_DIR",
                "UV_CACHE_DIR",
                "HF_HOME",
                "HF_HUB_CACHE",
                "NPM_CONFIG_CACHE",
                "XDG_CACHE_HOME",
            )
            if key in confined
        },
        "provisioned_components": provisioned,
    }


def _run_daemon_foreground(ws, bind_host, bind_port, *, as_json=False):
    import chassis.cli.main as _cli_main
    from chassis.daemon.pidfile import clear_pidfile, write_pidfile
    write_pidfile(ws, host=bind_host, port=bind_port)
    try:
        _cli_main.uvicorn.run(_cli_main.create_app(workspace=ws), host=bind_host, port=bind_port, log_level="info")
    finally:
        clear_pidfile(ws)


def _resolve_bind(ws, host, port):
    settings = ConfigStore(ws).load_settings()
    return host or settings.daemon_host, port or settings.daemon_port

def _emit(payload, as_json, text=""):
    if as_json:
        typer.echo(json.dumps(payload, indent=2, default=str))
    elif text:
        typer.echo(text)


class DaemonProxySession:
    """Single-client proxy to a live daemon, probing `/api/v1/health` at most once."""

    def __init__(self, ws: Workspace) -> None:
        self.ws = ws
        self._client: Any = None
        self._probed = False
        self._base = ""
        self._headers: dict[str, str] = {}
        self.reachable: bool = False
        self.workspace_matches: bool | None = None

    def __enter__(self) -> DaemonProxySession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                self._client.close()
            self._client = None

    def probe(self) -> bool:
        if self._probed:
            return self.reachable
        self._probed = True
        import httpx

        try:
            settings = ConfigStore(self.ws).load_settings()
            self._base = format_http_url(connect_host_for_bind(settings.daemon_host), settings.daemon_port)
            if admin_token := SecretsStore(self.ws).get_admin_token():
                self._headers = {"Authorization": f"Bearer {admin_token}"}
            self._client = httpx.Client(trust_env=False)
            health = self._client.get(f"{self._base}/api/v1/health", headers=self._headers, timeout=0.75)
            if health.status_code != 200:
                return self.reachable
            data = health.json()
            if not isinstance(data, dict) or "router_connected" not in data:
                return self.reachable
            reported = data.get("chassis_home")
            if isinstance(reported, str) and reported.strip():
                self.workspace_matches = Path(reported).expanduser().resolve() == self.ws.root.resolve()
                if not self.workspace_matches:
                    return self.reachable
            self.reachable = True
        except Exception:
            self.reachable = False
        return self.reachable

    def request(self, method: str, path: str, *, json_body: dict[str, Any] | None = None, timeout: float = 30.0) -> tuple[bool, int, Any]:
        if not self.probe():
            return False, 0, None
        try:
            resp = self._client.request(method, f"{self._base}{path}", headers=self._headers, json=json_body, timeout=timeout)
        except Exception:
            return False, 0, None
        try:
            payload = resp.json()
        except Exception:
            payload = {"detail": resp.text}
        return True, resp.status_code, payload


def _try_daemon_request(
    ws: Workspace,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[bool, int, Any]:
    """Proxy a mutating CLI command to a live local Chassis daemon when reachable.

    Returns `(reached_daemon, status_code, parsed_payload)`. If no local Chassis daemon is
    listening on the configured host/port, returns `(False, 0, None)` for offline fallback.

    Always attaches `CHASSIS_ADMIN_TOKEN` as Bearer auth when present; the daemon accepts
    a valid admin token in every bind/auth mode.
    """
    with DaemonProxySession(ws) as session:
        return session.request(method, path, json_body=json_body, timeout=timeout)


def _check_daemon_workspace(ws: Workspace) -> tuple[bool, bool | None, int, Any]:
    """Check whether a live daemon is reachable and bound to `ws`.

    Returns `(reached, workspace_matches, status_code, payload)` where
    `workspace_matches` is `True`/`False` when `/api/v1/system/status` reports
    `chassis_home`, or `None` if the daemon did not report `chassis_home`.
    """
    import chassis.cli.main as _cli_main

    # _try_daemon_request already health-probes (once, via DaemonProxySession)
    # and rejects foreign chassis_home, so no redundant /api/v1/health call here.
    reached, status_code, status_body = _cli_main._try_daemon_request(
        ws, "GET", "/api/v1/system/status"
    )
    if not reached:
        return False, None, 0, None
    if 200 <= status_code < 300 and isinstance(status_body, dict):
        reported_home = status_body.get("chassis_home")
        if isinstance(reported_home, str) and reported_home.strip():
            matches = Path(reported_home).expanduser().resolve() == ws.root.resolve()
            return True, matches, status_code, status_body
        return True, None, status_code, status_body
    return True, None, status_code, status_body


def _resolve_daemon_target(
    ws: Workspace,
    *,
    as_json: bool,
    error_context: dict[str, Any] | None = None,
) -> tuple[bool, bool | None]:
    """Check daemon workspace identity and exit immediately on unexpected daemon status errors."""
    reached, ws_matches, status_sc, status_body = _check_daemon_workspace(ws)
    if reached and ws_matches is None and not (200 <= status_sc < 300 or status_sc == 404):
        detail = status_body.get("detail", status_body) if isinstance(status_body, dict) else status_body
        msg = f"Daemon status check failed ({status_sc}): {detail}"
        err_payload: dict[str, Any] = {**(error_context or {}), "error": msg}
        _emit(err_payload, as_json, msg)
        raise typer.Exit(code=1)
    return reached, ws_matches


def _compile_and_promote_router(ws: Workspace, store: ConfigStore, settings: Any, *, allow_system_llama_swap: bool = False) -> tuple[bool, str | None, list[str]]:
    """Compile llama-swap.yaml and validate via `llama-swap -validate` when available."""
    import shutil as _sh

    import chassis.cli.main as _cli_main
    from chassis.core.config_store import atomic_write_text
    from chassis.router.compiler import (
        compile_llama_swap_config,
        make_llama_swap_validator,
        stage_and_promote_router_config,
    )

    hw = store.load_hardware() or _cli_main.probe_hardware(settings)
    compiled = compile_llama_swap_config(
        workspace=ws, hw=hw, configs=store.list_configs(), roles=store.load_roles(), settings=settings
    )
    warnings: list[str] = []
    binary: Path | None = None
    try:
        binary = ws.resolve_component_binary(store.load_upstream_lock(), "llama-swap")
    except Exception:
        binary = None
    if binary is None and allow_system_llama_swap:
        w = _sh.which("llama-swap")
        if w:
            binary = Path(w)
            warnings.append(f"Using external system llama-swap on PATH: {binary} (--allow-system-llama-swap)")
    if binary and binary.is_file():
        stage_and_promote_router_config(workspace=ws, compiled=compiled, validator=make_llama_swap_validator(binary))
        return True, None, warnings
    atomic_write_text(ws.llama_swap_yaml, compiled.yaml_text)
    if binary is None:
        return False, "llama-swap not provisioned in upstream.lock.json; run 'chassis engine install llama-swap'", warnings
    return False, None, warnings


def _resolve_gpu_bindings(hw: Any, gpu_selectors: list[str] | None) -> list[ConfigGpuBinding]:
    if not gpu_selectors:
        return [ConfigGpuBinding(pool=hw.gpus[0].pool, pci_bus_id=hw.gpus[0].pci_bus_id, gpu_uuid=hw.gpus[0].gpu_uuid)] if hw.gpus else []
    bindings: list[ConfigGpuBinding] = []
    seen: set[str] = set()
    for selector in gpu_selectors:
        match = next(
            (g for g in hw.gpus if selector.lower() in {g.pool.lower(), g.pci_bus_id.lower(), g.gpu_uuid.lower()}),
            None,
        )
        if match is None:
            available = ", ".join(g.pool for g in hw.gpus) or "none"
            raise ValueError(f"GPU {selector!r} not found; available GPUs: {available}")
        if match.gpu_uuid not in seen:
            seen.add(match.gpu_uuid)
            bindings.append(ConfigGpuBinding(pool=match.pool, pci_bus_id=match.pci_bus_id, gpu_uuid=match.gpu_uuid))
    return bindings


def _parse_kv_quant(
    kv_quant: str | None,
    kv_k: str | None,
    kv_v: str | None,
    *,
    default_k: str = "q8_0",
    default_v: str = "q8_0",
) -> tuple[str, str]:
    k, v = default_k, default_v
    if kv_quant:
        raw = kv_quant.strip()
        if ":" in raw:
            left, right = raw.split(":", 1)
            k = left.strip() or k
            v = right.strip() or v
        elif raw:
            k = raw
            v = raw
    if kv_k:
        k = kv_k.strip()
    if kv_v:
        v = kv_v.strip()
    return k, v


def _coerce_override_value(raw: str) -> Any:
    val = raw.strip()
    low = val.lower()
    if low in {"true", "yes"}:
        return True
    if low in {"false", "no"}:
        return False
    if low in {"null", "none"}:
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _parse_key_value_items(items: list[str] | None, *, flag_name: str, coerce: bool = True) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid {flag_name} value {item!r}: expected KEY=VALUE")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid {flag_name} value {item!r}: key cannot be empty")
        parsed[key] = _coerce_override_value(raw_val) if coerce else raw_val
    return parsed


def _resolve_companion_path(raw: Path | None, *, flag_name: str) -> str | None:
    if raw is None:
        return None
    resolved = raw.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{flag_name} path does not exist or is not a file: {resolved}")
    return str(resolved)


def _unpin_roles(store: ConfigStore, config_id: str) -> list[str]:
    roles = store.load_roles()
    unpinned = roles.unpin_config(config_id)
    if unpinned:
        store.save_roles(roles)
    return unpinned

def _compile_quiet(ws: Workspace, store: ConfigStore, *, allow_system_llama_swap: bool = False) -> tuple[bool, str | None, list[str]]:
    try:
        return _compile_and_promote_router(ws, store, store.load_settings(), allow_system_llama_swap=allow_system_llama_swap)
    except Exception as exc:
        return False, str(exc), []

def _validate_config_id_collision(store: ConfigStore, config_id: str) -> str | None:
    if any(r.id == config_id for r in store.load_roles().roles):
        return f"Config ID {config_id!r} collides with an existing API role ID"
    return None

def _load_enabled_config(store: ConfigStore, config_id: str) -> RunConfig | None:
    cfg = store.load_config(config_id)
    if cfg is None or not cfg.enabled or cfg.status == "disabled":
        return None
    return cfg

def _pin_role(store: ConfigStore, role_id: str, config_id: str | None, *, label: str | None = None, color: str | None = None, desc: str | None = None) -> ApiRole:
    from chassis.core.config_store import ensure_role_tag_on_config
    from chassis.core.models import DEFAULT_ROLE_PALETTE

    roles = store.load_roles()
    existing = roles.get(role_id)
    if existing is None:
        default_color = DEFAULT_ROLE_PALETTE[len(roles.roles) % len(DEFAULT_ROLE_PALETTE)]
        role = ApiRole(id=role_id, label=label or role_id.replace("_", " ").replace("-", " ").title(), color=color or default_color, desc=desc or "", config_id=config_id)
    else:
        role = existing.model_copy(update={**({"label": label} if label is not None else {}), **({"color": color} if color is not None else {}), **({"desc": desc} if desc is not None else {}), "config_id": config_id})
    roles.upsert(role)
    store.save_roles(roles)
    ensure_role_tag_on_config(store, role.id, role.config_id)
    return role

def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    typer.echo("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    typer.echo("  ".join("-" * w for w in widths))
    for row in rows:
        typer.echo("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
