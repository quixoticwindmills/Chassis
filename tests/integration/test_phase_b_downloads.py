"""Integration tests for Phase B async multi-file HF downloader, Range resume, and download jobs API."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.library.hf_downloader import (
    HuggingFaceClient,
    expand_gguf_shards,
    resolve_managed_dest_dir,
)
from tests.fakes.fake_nvml import make_heterogeneous_dual_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf


class _StubHFServer:
    """Local HTTP stub emulating HF recursive tree API, multi-shard GGUF, safetensors, and Range resume."""

    def __init__(self) -> None:
        self.trees: dict[str, list[dict[str, Any]]] = {}
        self.files: dict[str, bytes] = {}
        self.tree_queries: list[dict[str, list[str]]] = []
        self.range_headers: list[tuple[str, str | None]] = []
        self.slow_files: set[str] = set()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path

                if path.startswith("/api/models/") and path.endswith("/tree/main"):
                    repo_id = path[len("/api/models/") : -len("/tree/main")]
                    parent.tree_queries.append(parse_qs(parsed.query))
                    entries = parent.trees.get(repo_id)
                    if entries is None:
                        self.send_response(404)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    body = json.dumps(entries).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if "/resolve/main/" in path:
                    data = parent.files.get(path)
                    if data is None:
                        self.send_response(404)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return

                    range_hdr = self.headers.get("Range")
                    parent.range_headers.append((path, range_hdr))

                    start = 0
                    status = 200
                    if range_hdr and range_hdr.startswith("bytes="):
                        spec = range_hdr[len("bytes=") :].split("-", 1)[0]
                        if spec.isdigit():
                            start = int(spec)
                            if start >= len(data):
                                self.send_response(416)
                                self.send_header("Content-Range", f"bytes */{len(data)}")
                                self.send_header("Content-Length", "0")
                                self.end_headers()
                                return
                            status = 206

                    chunk = data[start:]
                    self.send_response(status)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Accept-Ranges", "bytes")
                    if status == 206:
                        self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()

                    if path in parent.slow_files:
                        # Stream slowly so tests can observe active status and cancel mid-flight
                        step = max(1, len(chunk) // 20)
                        for idx in range(0, len(chunk), step):
                            try:
                                self.wfile.write(chunk[idx : idx + step])
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                return
                            time.sleep(0.05)
                    else:
                        self.wfile.write(chunk)
                    return

                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        ThreadingHTTPServer.allow_reuse_address = True
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.server.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _make_gguf_bytes(tmp_path: Path, name: str, metadata: dict[str, Any]) -> bytes:
    p = tmp_path / name
    write_synthetic_gguf(p, metadata)
    return p.read_bytes()


@pytest.mark.asyncio
async def test_recursive_tree_and_gguf_shard_expansion(tmp_path: Path) -> None:
    stub = _StubHFServer()
    shard1 = _make_gguf_bytes(tmp_path, "s1.gguf", {"general.architecture": "qwen3"})
    shard2 = _make_gguf_bytes(tmp_path, "s2.gguf", {"general.architecture": "qwen3"})
    repo = "unsloth/Qwen3-32B-GGUF"
    p1 = "UD-Q4_K_XL/Qwen3-32B-UD-Q4_K_XL-00001-of-00002.gguf"
    p2 = "UD-Q4_K_XL/Qwen3-32B-UD-Q4_K_XL-00002-of-00002.gguf"
    other = "Q8_0/Qwen3-32B-Q8_0.gguf"

    stub.trees[repo] = [
        {
            "type": "file",
            "path": p2,
            "lfs": {"size": len(shard2), "oid": hashlib.sha256(shard2).hexdigest()},
        },
        {
            "type": "file",
            "path": p1,
            "lfs": {"size": len(shard1), "oid": hashlib.sha256(shard1).hexdigest()},
        },
        {
            "type": "file",
            "path": other,
            "lfs": {"size": 100, "oid": "a" * 64},
        },
    ]
    stub.files[f"/{repo}/resolve/main/{p1}"] = shard1
    stub.files[f"/{repo}/resolve/main/{p2}"] = shard2
    stub.start()

    try:
        ws = Workspace(tmp_path / "ws")
        secrets = SecretsStore(ws)
        events: list[dict[str, Any]] = []

        async def _on_prog(ev: dict[str, Any]) -> None:
            events.append(ev)

        hf = HuggingFaceClient(ws, secrets, api_base_url=stub.base_url, on_progress=_on_prog)
        files = await hf.list_repo_files(repo)
        assert stub.tree_queries[-1].get("recursive") == ["true"]
        assert len(files) == 3

        expanded = expand_gguf_shards(p1, files)
        assert [e["path"] for e in expanded] == [p1, p2]

        dest_dir, results = await hf.download_snapshot(repo, filename=p1)
        assert dest_dir == (ws.models_dir / "qwen3-32b" / "gguf" / "UD-Q4_K_XL").resolve()
        assert len(results) == 2
        assert (dest_dir / Path(p1).name).read_bytes() == shard1
        assert (dest_dir / Path(p2).name).read_bytes() == shard2
        assert events
        assert events[-1]["downloaded_bytes"] == len(shard1) + len(shard2)
        assert events[-1]["total_bytes"] == len(shard1) + len(shard2)
    finally:
        stub.stop()


@pytest.mark.asyncio
async def test_safetensors_snapshot_layout_and_path_traversal_rejection(tmp_path: Path) -> None:
    stub = _StubHFServer()
    repo = "Qwen/Qwen3-8B-AWQ"
    cfg_bytes = json.dumps({"model_type": "qwen3", "quantization_config": {"quant_method": "awq"}}).encode()
    weights_bytes = b"SAFETENSORS_WEIGHTS_" * 512
    jinja_bytes = b"{% for m in messages %}{{ m.content }}{% endfor %}"
    readme_bytes = b"# Ignored README"

    stub.trees[repo] = [
        {"type": "file", "path": "config.json", "size": len(cfg_bytes)},
        {
            "type": "file",
            "path": "model-00001-of-00001.safetensors",
            "lfs": {"size": len(weights_bytes), "oid": hashlib.sha256(weights_bytes).hexdigest()},
        },
        {"type": "file", "path": "chat_template.jinja", "size": len(jinja_bytes)},
        {"type": "file", "path": "README.md", "size": len(readme_bytes)},
    ]
    stub.files[f"/{repo}/resolve/main/config.json"] = cfg_bytes
    stub.files[f"/{repo}/resolve/main/model-00001-of-00001.safetensors"] = weights_bytes
    stub.files[f"/{repo}/resolve/main/chat_template.jinja"] = jinja_bytes
    stub.files[f"/{repo}/resolve/main/README.md"] = readme_bytes
    stub.start()

    try:
        ws = Workspace(tmp_path / "ws")
        secrets = SecretsStore(ws)
        hf = HuggingFaceClient(ws, secrets, api_base_url=stub.base_url)

        dest_dir, results = await hf.download_snapshot(
            repo,
            include_patterns=["*.safetensors", "*.json", "*.jinja"],
            family_slug="qwen3-8b",
            variant_slug="AWQ-4bit",
        )
        assert dest_dir == (ws.models_dir / "qwen3-8b" / "safetensors" / "AWQ-4bit").resolve()
        names = {r.dest_path.name for r in results}
        assert names == {"config.json", "model-00001-of-00001.safetensors", "chat_template.jinja"}
        assert not (dest_dir / "README.md").exists()

        # Path traversal rejection checks
        with pytest.raises(ValueError):
            resolve_managed_dest_dir(ws.models_dir, repo, family_slug="../escape")
        with pytest.raises(ValueError):
            resolve_managed_dest_dir(ws.models_dir, repo, variant_slug="a/b")
        with pytest.raises(ValueError):
            resolve_managed_dest_dir(ws.models_dir, repo, dest_subdir="../../outside")
        with pytest.raises(ValueError):
            await hf.download_file(repo, "../../etc/passwd")
    finally:
        stub.stop()


@pytest.mark.asyncio
async def test_range_resume_and_full_file_sha256_verification(tmp_path: Path) -> None:
    stub = _StubHFServer()
    repo = "org/Resume-Test-GGUF"
    filename = "resume-Q4_K_M.gguf"
    payload = b"RESUMABLE_WEIGHT_DATA_" * 1024
    expected_sha = hashlib.sha256(payload).hexdigest()
    stub.files[f"/{repo}/resolve/main/{filename}"] = payload
    stub.start()

    try:
        ws = Workspace(tmp_path / "ws")
        ws.ensure_layout()
        secrets = SecretsStore(ws)
        hf = HuggingFaceClient(ws, secrets, api_base_url=stub.base_url)

        target_dir = ws.models_dir / "resume-test" / "gguf" / "Q4_K_M"
        target_dir.mkdir(parents=True, exist_ok=True)
        part_path = target_dir / f".{filename}.part"
        split = len(payload) // 3
        part_path.write_bytes(payload[:split])

        res = await hf.download_file(
            repo,
            filename,
            expected_sha256=expected_sha,
        )
        assert res.dest_path == target_dir / filename
        assert res.dest_path.read_bytes() == payload
        assert res.sha256 == expected_sha
        assert not part_path.exists()
        assert (f"/{repo}/resolve/main/{filename}", f"bytes={split}-") in stub.range_headers

        # Corrupt .part file that fails full-file SHA-256 MUST be rejected and unlinked
        bad_dir = ws.models_dir / "bad-resume"
        bad_dir.mkdir(parents=True, exist_ok=True)
        bad_part = bad_dir / f".{filename}.part"
        bad_part.write_bytes(b"X" * split)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            await hf.download_file(
                repo,
                filename,
                dest_subdir="bad-resume",
                expected_sha256=expected_sha,
            )
        assert not bad_part.exists()
        assert not (bad_dir / filename).exists()
    finally:
        stub.stop()


@pytest.mark.asyncio
async def test_download_jobs_api_lifecycle_and_cancellation(tmp_path: Path) -> None:
    stub = _StubHFServer()
    repo = "org/ApiModel-GGUF"
    fast_file = "ApiModel-Q4_K_M.gguf"
    slow_file = "ApiModel-Q8_0.gguf"
    fast_bytes = _make_gguf_bytes(tmp_path, "fast.gguf", {"general.architecture": "qwen3"})
    slow_bytes = b"SLOW_STREAM_" * 2000

    stub.trees[repo] = [
        {
            "type": "file",
            "path": fast_file,
            "lfs": {"size": len(fast_bytes), "oid": hashlib.sha256(fast_bytes).hexdigest()},
        },
        {
            "type": "file",
            "path": slow_file,
            "lfs": {"size": len(slow_bytes), "oid": hashlib.sha256(slow_bytes).hexdigest()},
        },
    ]
    stub.files[f"/{repo}/resolve/main/{fast_file}"] = fast_bytes
    stub.files[f"/{repo}/resolve/main/{slow_file}"] = slow_bytes
    stub.slow_files.add(f"/{repo}/resolve/main/{slow_file}")
    stub.start()

    try:
        ws = Workspace(tmp_path / "ws")
        app = create_app(
            workspace=ws,
            nvml_backend=make_heterogeneous_dual_nvml(),
            start_telemetry=False,
            start_router_sse=False,
        )
        state = app.state.chassis
        state.hf_client.api_base_url = stub.base_url

        # Test path traversal returns 422 immediately via API
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            bad = await client.post(
                "/api/v1/downloads/hf",
                json={"repo_id": repo, "filename": "../evil.gguf"},
            )
            assert bad.status_code == 422

            # 1. Start fast job -> 202 Accepted, wait for completion, verify scan & family link
            start_resp = await client.post(
                "/api/v1/downloads/hf",
                json={"repo_id": repo, "filename": fast_file, "family_slug": "api-model"},
            )
            assert start_resp.status_code == 202
            job_data = start_resp.json()
            job_id = job_data["job_id"]
            assert job_data["status"] in {"queued", "downloading"}

            for _ in range(50):
                poll = await client.get(f"/api/v1/downloads/{job_id}")
                assert poll.status_code == 200
                cur = poll.json()
                if cur["status"] in {"completed", "failed", "cancelled"}:
                    break
                await asyncio.sleep(0.05)

            assert cur["status"] == "completed"
            assert cur["bytes_downloaded"] == len(fast_bytes)
            assert Path(cur["dest_dir"], fast_file).is_file()

            # Verify automatic ArtifactRegistry.scan() & family assignment ran
            families = state.config_store.load_model_families()
            assert any(f.family_id == "api-model" and f.artifact_ids for f in families.families)

            # List jobs includes completed job
            list_resp = await client.get("/api/v1/downloads")
            assert list_resp.status_code == 200
            assert any(j["job_id"] == job_id for j in list_resp.json()["downloads"])

            # Delete finished job removes it
            del_done = await client.delete(f"/api/v1/downloads/{job_id}")
            assert del_done.status_code == 200
            assert del_done.json()["deleted"] is True
            assert (await client.get(f"/api/v1/downloads/{job_id}")).status_code == 404

            # 2. Start slow job -> cancel mid-flight via DELETE
            slow_resp = await client.post(
                "/api/v1/downloads/hf",
                json={"repo_id": repo, "filename": slow_file},
            )
            assert slow_resp.status_code == 202
            slow_id = slow_resp.json()["job_id"]
            await asyncio.sleep(0.1)

            cancel_resp = await client.delete(f"/api/v1/downloads/{slow_id}")
            assert cancel_resp.status_code == 200
            cancel_data = cancel_resp.json()
            assert cancel_data["deleted"] is True
            assert cancel_data["status"] == "cancelled"
    finally:
        stub.stop()
