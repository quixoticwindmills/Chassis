"""Integration tests for Phase 1.4: Plugin reverse proxy header stripping, SSRF protection, ComfyUI sandbox, and fail-closed semver checks."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chassis.core.models import PluginManifest, PluginRuntimeConfig, PluginUiConfig
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.ecosystem.plugins import (
    check_api_version_range,
    load_builtin_manifest,
    validate_plugin_upstream_url,
)
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml


def test_plugin_semver_fail_closed_and_comfyui_sandboxed() -> None:
    assert check_api_version_range(">=1.0.0 <2.0.0", (1, 0, 0)) is True
    assert check_api_version_range("bogus", (1, 0, 0)) is False
    assert check_api_version_range("", (1, 0, 0)) is False
    assert check_api_version_range(">=1.0.0 garbage", (1, 0, 0)) is False

    # ComfyUI built-in manifest MUST use sandboxed_iframe (never proxy_first_party)
    comfy = load_builtin_manifest("comfyui")
    assert comfy.ui.mount_mode == "sandboxed_iframe"

    # Upstream URL validation
    assert validate_plugin_upstream_url("http://127.0.0.1:8188", daemon_port=8420) == "http://127.0.0.1:8188"
    assert validate_plugin_upstream_url("http://localhost:9000", daemon_port=8420) == "http://localhost:9000"
    for bad_url in (
        "http://169.254.169.254/latest/meta-data",
        "http://192.168.1.10:8080",
        "http://127.0.0.1:8420",
        "https://127.0.0.1:8188",
        "http://user:pass@127.0.0.1:8188",
        "file:///etc/passwd",
    ):
        with pytest.raises(ValueError):
            validate_plugin_upstream_url(bad_url, daemon_port=8420)


def test_plugin_proxy_strips_sensitive_headers_blocks_ssrf_and_supports_root_path(tmp_path: Path) -> None:
    captured_headers: dict[str, str] = {}
    captured_paths: list[str] = []

    class MockUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_GET(self) -> None:  # noqa: N802
            captured_paths.append(self.path)
            captured_headers.clear()
            for k, v in self.headers.items():
                captured_headers[k.lower()] = v
            body = json.dumps({"ok": True, "path": self.path}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Set-Cookie", "evil=1; Path=/")
            self.send_header("Location", "https://evil.example/phish")
            self.end_headers()
            self.wfile.write(body)

    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    try:
        ws = Workspace(tmp_path / "ws")
        ws.ensure_layout()
        app = create_app(
            workspace=ws,
            nvml_backend=make_single_3090_nvml(),
            config_validator=validate_llama_swap_yaml,
            start_telemetry=False,
            start_router_sse=False,
        )

        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            # SSRF URLs rejected on install (400)
            for ssrf_url in ("http://169.254.169.254/latest/meta-data", "http://127.0.0.1:8420"):
                bad_manifest = PluginManifest(
                    id="ssrf-test",
                    name="SSRF Test",
                    version="1.0.0",
                    ui=PluginUiConfig(tab_label="SSRF", route="/plugins/ssrf-test/", mount_mode="proxy_first_party"),
                    runtime=PluginRuntimeConfig(upstream_url=ssrf_url),
                )
                r_bad = client.post("/api/v1/plugins", json=bad_manifest.model_dump(mode="json"))
                assert r_bad.status_code == 400

            # Path traversal plugin.id rejected by Pydantic (422)
            r_trav = client.post(
                "/api/v1/plugins",
                json={
                    "id": "../settings",
                    "name": "Evil",
                    "version": "1.0.0",
                    "ui": {"tab_label": "Evil", "route": "/plugins/evil/"},
                },
            )
            assert r_trav.status_code == 422

            # Install valid first-party plugin
            chariot = load_builtin_manifest("chariot")
            chariot.runtime.upstream_url = f"http://127.0.0.1:{port}"
            r_ok = client.post("/api/v1/plugins", json=chariot.model_dump(mode="json"))
            assert r_ok.status_code == 201
            chariot_token = r_ok.json()["token"]

            # Proxy strips Authorization, Cookie, X-Api-Key, Tailscale-User-* and response Set-Cookie / cross-origin Location
            resp = client.get(
                "/plugins/chariot/status",
                headers={
                    "Cookie": "session=secret",
                    "X-Api-Key": "super-secret",
                    "Tailscale-User-Login": "alice@example.com",
                },
            )
            assert resp.status_code == 200
            assert "authorization" not in captured_headers
            assert "cookie" not in captured_headers
            assert "x-api-key" not in captured_headers
            assert "tailscale-user-login" not in captured_headers
            assert captured_headers.get("x-chassis-plugin-id") == "chariot"
            assert captured_headers.get("x-chassis-plugin-token") == chariot_token
            assert "set-cookie" not in {k.lower() for k in resp.headers}
            assert "location" not in {k.lower() for k in resp.headers}

            # Route without trailing slash (/plugins/chariot) works
            resp_root = client.get("/plugins/chariot")
            assert resp_root.status_code == 200
            assert captured_paths[-1] == "/"

            # Plugin token CANNOT call /plugins/* proxy
            r_plg = client.get(
                "/plugins/chariot/status",
                headers={"Authorization": f"Bearer {chariot_token}"},
            )
            assert r_plg.status_code == 403
    finally:
        srv.shutdown()
        srv.server_close()
