"""Integration tests for EgressWatchdog allowlist proxy, audit logging, and HF fast downloader."""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.audit_repo import AuditRepository
from chassis.library.egress_watchdog import EgressWatchdog
from chassis.library.hf_downloader import HuggingFaceClient


class _MockUpstreamServer:
    """Local HTTP server emulating HF Hub search, repo tree, and weight file downloads."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.received_auth_headers: list[str] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:  # noqa: N802
                parent.received_auth_headers.append(self.headers.get("Authorization", ""))
                if self.path.startswith("/api/models?"):
                    body = json.dumps(
                        [{"id": "Qwen/Qwen4-35B-A3B-GGUF", "downloads": 99999, "likes": 500, "gated": False}]
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/Qwen/Qwen4-35B-A3B-GGUF/resolve/main/model.gguf":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(parent.payload)))
                    self.end_headers()
                    self.wfile.write(parent.payload)
                    return

                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        ThreadingHTTPServer.allow_reuse_address = True
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.server.server_address[1])
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.asyncio
async def test_egress_watchdog_allow_block_audit_and_hf_download(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    secrets = SecretsStore(ws)

    payload = b"GGUF_MOCK_MODEL_WEIGHTS_" * 1024
    expected_sha = hashlib.sha256(payload).hexdigest()
    upstream = _MockUpstreamServer(payload)
    upstream.start()

    try:
        async with Database(ws.db_path) as db:
            await db.migrate()
            audit = AuditRepository(db)

            # Allow `127.0.0.1` (our local mock HF server) and `*.hf.co`, block `evil.example.com`
            watchdog = EgressWatchdog(
                allowlist=["127.0.0.1", "*.hf.co"],
                audit_repo=audit,
                allow_private_ips=True,
            )
            proxy_url = await watchdog.start()

            try:
                # 1. Blocked host MUST receive 403 + X-Chassis-Egress-Blocked and be recorded in audit_events
                async with httpx.AsyncClient(proxy=proxy_url, timeout=5.0) as client:
                    blocked = await client.get("http://evil.example.com/exfil")
                    assert blocked.status_code == 403
                    assert blocked.headers.get("X-Chassis-Egress-Blocked") == "true"

                # 2. HF search + download routed through EgressWatchdog with saved HF_TOKEN + SHA-256 verify
                progress_events: list[dict] = []

                async def _on_progress(ev: dict) -> None:
                    progress_events.append(ev)

                hf = HuggingFaceClient(
                    ws,
                    secrets,
                    proxy_url=proxy_url,
                    api_base_url=f"http://127.0.0.1:{upstream.port}",
                    on_progress=_on_progress,
                )
                hf.save_token("hf_test_token_xyz")
                assert hf.has_token() is True

                search_res = await hf.search_models("Qwen4")
                assert len(search_res) == 1
                assert search_res[0]["repo_id"] == "Qwen/Qwen4-35B-A3B-GGUF"

                dl = await hf.download_file(
                    "Qwen/Qwen4-35B-A3B-GGUF",
                    "model.gguf",
                    expected_sha256=expected_sha,
                )
                assert dl.dest_path.is_file()
                assert dl.sha256 == expected_sha
                assert dl.size_bytes == len(payload)
                assert dl.xet_enabled is False
                assert progress_events
                assert "Bearer hf_test_token_xyz" in upstream.received_auth_headers

                # 3. SHA-256 mismatch MUST fail cleanly and not leave corrupt partial files
                with pytest.raises(ValueError, match="SHA-256 mismatch"):
                    await hf.download_file(
                        "Qwen/Qwen4-35B-A3B-GGUF",
                        "model.gguf",
                        dest_subdir="bad_hash_test",
                        expected_sha256="0" * 64,
                    )
                assert not (ws.models_dir / "bad_hash_test" / "model.gguf").exists()

                # 4. Audit log contains both blocked and allowed egress decisions
                egress_audit = await audit.list_events(category="egress")
                actions = {ev["action"] for ev in egress_audit}
                assert "egress_blocked" in actions
                assert "egress_allowed" in actions
            finally:
                await watchdog.stop()
    finally:
        upstream.stop()
