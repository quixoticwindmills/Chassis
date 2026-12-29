#!/usr/bin/env python3
"""Standalone FakeLlamaSwap emulating mostlygeek/llama-swap for integration & update canary tests.

Supports:
- `-config <yaml> -validate` strict schema validation (catches duplicate aliases/setParamsByID)
- `-listen <host:port> -watch-config` live YAML hot reload
- `authFile` sha256: Bearer verification (hot-reloaded)
- `profiles.default.pins` (`ApiRole` -> `RunConfig`) + `PUT /api/profiles/active`
- `filters.setParamsByID` and `filters.stripParams` payload rewriting
- `includeAliasesInList` on `GET /v1/models`
- `POST /api/models/pause[/:id]` & `POST /api/models/resume[/:id]`
- `GET /api/events` SSE streaming `ProcessStateChange`, `InFlightRequests`, `ChatCompletionStats`
- `/v1/chat/completions` streaming (supports optional `delay_ms` to test in-flight deferral & daemon restart)
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import queue
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml


def validate_llama_swap_yaml(config_path: Path) -> tuple[bool, str]:
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"YAML parse error: {exc}"
    if not isinstance(data, dict):
        return False, "Root config must be a YAML mapping"
    models = data.get("models")
    if not isinstance(models, dict):
        return False, "Missing or invalid 'models' mapping"

    seen_ids: set[str] = set()
    for model_id, mcfg in models.items():
        if not isinstance(mcfg, dict):
            return False, f"Model {model_id!r} must be a mapping"
        if "cmd" not in mcfg or not str(mcfg.get("cmd") or "").strip():
            return False, f"Model {model_id!r} missing or empty required 'cmd'"
        if model_id in seen_ids:
            return False, f"Duplicate model ID {model_id!r}"
        seen_ids.add(model_id)

        aliases = mcfg.get("aliases") or []
        filters = mcfg.get("filters") or {}
        set_params = filters.get("setParamsByID") or {}

        for alias in aliases:
            if alias in set_params:
                return False, f"Alias {alias!r} duplicated in both aliases and filters.setParamsByID"
            if alias in seen_ids:
                return False, f"Duplicate alias {alias!r}"
            seen_ids.add(alias)

        for param_id in set_params:
            if param_id != model_id:
                if param_id in seen_ids:
                    return False, f"Duplicate setParamsByID key {param_id!r}"
                seen_ids.add(param_id)

    # Validate llama-swap v285+ authFile structure (settings.path, no legacy `root` grant)
    for rule in data.get("auth") or []:
        if isinstance(rule, dict) and rule.get("use") == "authFile":
            settings_map = rule.get("settings")
            if not isinstance(settings_map, dict) or not settings_map.get("path"):
                return False, "authFile hook requires settings.path (absolute path)"
            af_path = Path(str(settings_map["path"]))
            if af_path.exists():
                af_data = yaml.safe_load(af_path.read_text(encoding="utf-8")) or {}
                for role in af_data.get("roles") or []:
                    if isinstance(role, dict) and "root" in (role.get("grants") or []):
                        return False, "authFile grant 'root' was removed in llama-swap v285; use explicit grants"

    return True, "Configuration is valid"


class FakeRouterState:
    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.lock = threading.RLock()
        self.config: dict[str, Any] = {}
        self.config_mtime: float = 0.0
        self.active_profile: str | None = None
        self.paused_all: bool = False
        self.paused_models: set[str] = set()
        self.in_flight: int = 0
        self.in_flight_by_model: dict[str, int] = {}
        self.model_states: dict[str, str] = {}
        self.subscribers: list[queue.Queue[tuple[str, dict[str, Any]]]] = []
        self.reload_config(force=True)

    def reload_config(self, *, force: bool = False) -> bool:
        try:
            st = self.config_path.stat()
        except OSError:
            return False
        if not force and st.st_mtime == self.config_mtime:
            return False
        ok, _ = validate_llama_swap_yaml(self.config_path)
        if not ok:
            return False
        data = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        with self.lock:
            self.config = data
            self.config_mtime = st.st_mtime
            startup_profile = (data.get("hooks") or {}).get("on_startup", {}).get("profile")
            if self.active_profile is None and startup_profile:
                self.active_profile = str(startup_profile)
            for mid in data.get("models", {}):
                self.model_states.setdefault(mid, "stopped")
        return True

    def broadcast(self, event_type: str, data: dict[str, Any]) -> None:
        with self.lock:
            subs = list(self.subscribers)
        for q in subs:
            with contextlib.suppress(queue.Full):
                q.put_nowait((event_type, data))

    def check_auth(self, auth_header: str) -> bool:
        auth_rules = self.config.get("auth") or []
        auth_file_path: Path | None = None
        for rule in auth_rules:
            if isinstance(rule, dict) and rule.get("use") == "authFile":
                settings_map = rule.get("settings")
                if isinstance(settings_map, dict) and settings_map.get("path"):
                    auth_file_path = Path(str(settings_map["path"]))
                    break
                if rule.get("file"):
                    auth_file_path = Path(str(rule["file"]))
                    break
        if auth_file_path is None or not auth_file_path.exists():
            return True
        auth_data = yaml.safe_load(auth_file_path.read_text(encoding="utf-8")) or {}
        keys: list[str] = []
        if isinstance(auth_data.get("keys"), list):
            keys = [str(entry["key"]) for entry in auth_data["keys"] if isinstance(entry, dict) and entry.get("key")]
        elif isinstance(auth_data.get("apiKeys"), list):
            keys = [str(k) for k in auth_data["apiKeys"]]
        if not keys:
            # Fail closed when authFile is configured with an empty key list
            return False
        if not auth_header.lower().startswith("bearer "):
            return False
        raw = auth_header[7:].strip()
        hashed = f"sha256:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"
        return hashed in keys or raw in keys

    def resolve_request_model(
        self, requested_id: str, payload: dict[str, Any]
    ) -> tuple[str | None, dict[str, Any]]:
        """Resolve ApiRole pin -> RunConfig, applying setParamsByID/stripParams overlays."""
        with self.lock:
            target = requested_id
            profiles = self.config.get("profiles") or {}
            if self.active_profile and self.active_profile in profiles:
                pins = (profiles[self.active_profile] or {}).get("pins") or {}
                if target in pins:
                    target = str(pins[target])

            models = self.config.get("models") or {}
            for config_id, mcfg in models.items():
                aliases = mcfg.get("aliases") or []
                filters = mcfg.get("filters") or {}
                set_params_map = filters.get("setParamsByID") or {}
                if target == config_id or target in aliases or target in set_params_map:
                    rewritten = dict(payload)
                    # Apply stripParams first
                    strip_raw = filters.get("stripParams") or ""
                    if isinstance(strip_raw, str) and strip_raw.strip():
                        for key in [k.strip() for k in strip_raw.split(",") if k.strip()]:
                            rewritten.pop(key, None)
                    # Apply setParamsByID overlay
                    if target in set_params_map and isinstance(set_params_map[target], dict):
                        for k, v in set_params_map[target].items():
                            rewritten[k] = v
                    if mcfg.get("useModelName"):
                        rewritten["model"] = mcfg["useModelName"]
                    else:
                        rewritten["model"] = config_id
                    return config_id, rewritten
            return None, payload

    def list_model_ids(self) -> list[str]:
        with self.lock:
            include_aliases = bool(self.config.get("includeAliasesInList", False))
            ids: list[str] = []
            for config_id, mcfg in (self.config.get("models") or {}).items():
                if mcfg.get("unlisted"):
                    continue
                ids.append(config_id)
                if include_aliases:
                    for alias in mcfg.get("aliases") or []:
                        ids.append(str(alias))
                    for pid in ((mcfg.get("filters") or {}).get("setParamsByID") or {}):
                        if pid != config_id:
                            ids.append(str(pid))
            active_prof = self.active_profile or "default"
            for role_id in ((self.config.get("profiles") or {}).get(active_prof) or {}).get("pins") or {}:
                ids.append(str(role_id))
            return list(dict.fromkeys(ids))


def _make_handler(state: FakeRouterState, stop_flag: threading.Event) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _authorized(self) -> bool:
            auth_hdr = self.headers.get("Authorization", "")
            if not state.check_auth(auth_hdr):
                self._send_json(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                return

            if self.path == "/v1/models":
                ids = state.list_model_ids()
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": mid, "object": "model"} for mid in ids],
                    },
                )
                return

            if self.path == "/running":
                with state.lock:
                    running = [
                        {"model": mid, "state": st}
                        for mid, st in state.model_states.items()
                        if st == "ready"
                    ]
                self._send_json(200, {"running": running})
                return

            if self.path == "/api/events":
                q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=200)
                with state.lock:
                    state.subscribers.append(q)
                    init_models = dict(state.model_states)
                    init_inflight = state.in_flight
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    # Emit initial snapshot
                    for mid, st in init_models.items():
                        frame = json.dumps({"type": "ProcessStateChange", "data": {"model": mid, "state": st}})
                        self.wfile.write(f"event: ProcessStateChange\ndata: {frame}\n\n".encode())
                    inf = json.dumps({"type": "InFlightRequests", "data": {"total": init_inflight}})
                    self.wfile.write(f"event: InFlightRequests\ndata: {inf}\n\n".encode())
                    self.wfile.flush()

                    while not stop_flag.is_set():
                        try:
                            ev_type, ev_data = q.get(timeout=0.1)
                            frame = json.dumps({"type": ev_type, "data": ev_data})
                            self.wfile.write(f"event: {ev_type}\ndata: {frame}\n\n".encode())
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with state.lock:
                        if q in state.subscribers:
                            state.subscribers.remove(q)
                return

            self._send_json(404, {"error": "not found"})

        def do_PUT(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8")) if raw else {}

            if self.path == "/api/profiles/active":
                name = body.get("name")
                with state.lock:
                    profiles = state.config.get("profiles") or {}
                    if name not in profiles:
                        self._send_json(404, {"error": f"Unknown profile {name!r}"})
                        return
                    state.active_profile = str(name)
                state.broadcast("ProfileChange", {"name": state.active_profile})
                self._send_json(200, {"active": state.active_profile})
                return

            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                return

            if self.path == "/api/models/pause":
                with state.lock:
                    state.paused_all = True
                self._send_json(200, {"paused": "*"})
                return

            if self.path.startswith("/api/models/pause/"):
                config_id = self.path.split("/api/models/pause/", 1)[1]
                with state.lock:
                    state.paused_models.add(config_id)
                self._send_json(200, {"paused": config_id})
                return

            if self.path == "/api/models/resume":
                with state.lock:
                    state.paused_all = False
                    state.paused_models.clear()
                self._send_json(200, {"resumed": "*"})
                return

            if self.path.startswith("/api/models/resume/"):
                config_id = self.path.split("/api/models/resume/", 1)[1]
                with state.lock:
                    state.paused_models.discard(config_id)
                self._send_json(200, {"resumed": config_id})
                return

            if self.path == "/api/models/unload" or self.path.startswith("/api/models/unload/"):
                self._send_json(200, {"unloaded": True})
                return

            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8")) if raw else {}
                req_model = str(body.get("model", ""))
                config_id, rewritten = state.resolve_request_model(req_model, body)
                if config_id is None:
                    self._send_json(404, {"error": f"Model {req_model!r} not found"})
                    return
                with state.lock:
                    if state.paused_all or config_id in state.paused_models:
                        self._send_json(503, {"error": f"Model {config_id!r} is paused"})
                        return
                    state.model_states[config_id] = "ready"
                    state.in_flight += 1
                    state.in_flight_by_model[config_id] = state.in_flight_by_model.get(config_id, 0) + 1
                    cur_total = state.in_flight
                    cur_map = dict(state.in_flight_by_model)

                state.broadcast("ProcessStateChange", {"model": config_id, "state": "ready"})
                state.broadcast("InFlightRequests", {"total": cur_total, "by_model": cur_map})

                try:
                    delay_s = float(body.get("delay_ms", 0)) / 1000.0
                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        chunks = [
                            {"resolved_config": config_id, "rewritten": rewritten, "token": "tok1"},
                            {"resolved_config": config_id, "token": "tok2"},
                        ]
                        for item in chunks:
                            if delay_s > 0:
                                time.sleep(delay_s / len(chunks))
                            payload = {
                                "id": "chatcmpl-swap",
                                "object": "chat.completion.chunk",
                                "model": rewritten["model"],
                                "choices": [
                                    {"index": 0, "delta": {"content": item["token"]}, "finish_reason": None}
                                ],
                                "chassis_debug": item,
                            }
                            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
                            self.wfile.flush()
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    else:
                        if delay_s > 0:
                            time.sleep(delay_s)
                        self._send_json(
                            200,
                            {
                                "id": "chatcmpl-swap",
                                "object": "chat.completion",
                                "model": rewritten["model"],
                                "resolved_config": config_id,
                                "rewritten_payload": rewritten,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": "ok"},
                                        "finish_reason": "stop",
                                    }
                                ],
                            },
                        )
                finally:
                    with state.lock:
                        state.in_flight = max(0, state.in_flight - 1)
                        state.in_flight_by_model[config_id] = max(
                            0, state.in_flight_by_model.get(config_id, 1) - 1
                        )
                        cur_total = state.in_flight
                        cur_map = dict(state.in_flight_by_model)
                    state.broadcast("InFlightRequests", {"total": cur_total, "by_model": cur_map})
                    state.broadcast("ChatCompletionStats", {"model": config_id, "tokens": 2})
                return

            self._send_json(404, {"error": "unknown endpoint"})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(prog="fake-llama-swap")
    parser.add_argument("-config", required=True)
    parser.add_argument("-validate", action="store_true")
    parser.add_argument("-watch-config", action="store_true")
    parser.add_argument("-listen", default="127.0.0.1:8080")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if args.validate:
        ok, msg = validate_llama_swap_yaml(cfg_path)
        print(msg, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    state = FakeRouterState(cfg_path)
    host, port_str = args.listen.rsplit(":", 1)
    stop_flag = threading.Event()
    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer((host, int(port_str)), _make_handler(state, stop_flag))
    if args.watch_config:

        def _watcher() -> None:
            while not stop_flag.is_set():
                state.reload_config()
                time.sleep(0.1)

        threading.Thread(target=_watcher, daemon=True).start()

    def _shutdown(_signum: int, _frame: object) -> None:
        stop_flag.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        stop_flag.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
