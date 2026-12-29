"""Integration tests for plugin manifests, strict scoped Bearer permissions, first-party proxy & ComfyUI pool template."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from chassis.core.models import PluginManifest, PluginRuntimeConfig, PluginUiConfig
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.ecosystem.plugins import build_comfyui_router_model_config, load_builtin_manifest
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml


def test_plugin_scoped_permissions_proxy_and_sandboxed_iframe(tmp_path: Path) -> None:
    # Start a mock first-party Chariot upstream HTTP server to verify proxy header injection
    captured_headers: dict[str, str] = {}

    class MockPluginServer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_GET(self) -> None:  # noqa: N802
            captured_headers["plugin_id"] = self.headers.get("X-Chassis-Plugin-Id", "")
            captured_headers["plugin_token"] = self.headers.get("X-Chassis-Plugin-Token", "")
            captured_headers["theme"] = self.headers.get("X-Chassis-Theme", "")
            body = json.dumps({"ok": True, "path": self.path}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockPluginServer)
    plugin_port = int(srv.server_address[1])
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
            # 1. Install Chariot (first-party proxy, HAS leases:write, NO power:write)
            chariot = load_builtin_manifest("chariot")
            chariot.runtime.upstream_url = f"http://127.0.0.1:{plugin_port}"
            r_chariot = client.post("/api/v1/plugins", json=chariot.model_dump(mode="json"))
            assert r_chariot.status_code == 201
            chariot_token = r_chariot.json()["token"]

            # 2. Install Canary (first-party proxy, HAS roles:write, NO leases:write)
            canary = load_builtin_manifest("canary")
            r_canary = client.post("/api/v1/plugins", json=canary.model_dump(mode="json"))
            assert r_canary.status_code == 201
            canary_token = r_canary.json()["token"]

            # 3. Install untrusted third-party sandboxed_iframe plugin
            third_party = PluginManifest(
                id="third-party-viz",
                name="Third Party Viz",
                version="0.1.0",
                ui=PluginUiConfig(
                    tab_label="Viz",
                    route="/plugins/third-party-viz/",
                    mount_mode="sandboxed_iframe",
                ),
                runtime=PluginRuntimeConfig(upstream_url="http://127.0.0.1:9999"),
                permissions=["configs:read"],
            )
            r_tp = client.post("/api/v1/plugins", json=third_party.model_dump(mode="json"))
            assert r_tp.status_code == 201
            assert r_tp.json()["plugin"]["iframe_sandbox"] == "allow-scripts allow-forms"

            # Verify strict permission enforcement:
            # - Canary (no leases:write) MUST get 403 on POST /api/v1/leases
            r_forbid_lease = client.post(
                "/api/v1/leases",
                headers={"Authorization": f"Bearer {canary_token}"},
                json={"mode": "router_exclusive", "target_config_id": "nonexistent"},
            )
            assert r_forbid_lease.status_code == 403

            # - Chariot (no power:write) MUST get 403 on POST /api/v1/power/apply
            r_forbid_power = client.post(
                "/api/v1/power/apply",
                headers={"Authorization": f"Bearer {chariot_token}"},
                json={"limits_w": {"0000:01:00.0": 250}},
            )
            assert r_forbid_power.status_code == 403

            # - Chariot (has configs:read) CAN read GET /api/v1/configs
            r_ok_slots = client.get(
                "/api/v1/configs",
                headers={"Authorization": f"Bearer {chariot_token}"},
            )
            assert r_ok_slots.status_code == 200

            # - First-party proxy forwards /plugins/chariot/status with scoped token + theme
            r_proxy = client.get("/plugins/chariot/status")
            assert r_proxy.status_code == 200
            assert r_proxy.json()["path"] == "/status"
            assert captured_headers["plugin_id"] == "chariot"
            assert captured_headers["plugin_token"] == chariot_token
            assert captured_headers["theme"] == "dark"

            # - Third-party sandboxed_iframe plugin CANNOT be reverse-proxied (403)
            r_tp_proxy = client.get("/plugins/third-party-viz/index.html")
            assert r_tp_proxy.status_code == 403

            # - ComfyUI pool template emits comfyui_auto + ignoreWebsockets + idleExclusions
            comfy_cfg = build_comfyui_router_model_config(
                comfyui_cmd="python main.py --port ${PORT}", gpu_pool="gpu0", vram_mib=12288
            )
            assert comfy_cfg["handler"] == "comfyui_auto"
            assert comfy_cfg["compat"]["ignoreWebsockets"] is True
            assert comfy_cfg["idleExclusions"] == ["/ws", "/api/jobs"]
            assert comfy_cfg["capacities"] == {"gpu0": 12288}
    finally:
        srv.shutdown()
        srv.server_close()
