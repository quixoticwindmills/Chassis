"""Automated ephemeral engine & staged `llama-swap` contract canaries."""

from __future__ import annotations

import asyncio
import contextlib
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from chassis.bench.corpus import build_corpus_prompt
from chassis.bench.sanity import run_sanity_gate
from chassis.bench.sse_metrics import measure_sse_completion
from chassis.core.models import (
    ApiRole,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    HardwareProfile,
    ModelArtifact,
    RolesConfig,
    RunConfig,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.secrets import SecretsStore, hash_api_key
from chassis.core.workspace import Workspace
from chassis.engines.base import EngineAdapter
from chassis.router.client import RouterClient
from chassis.router.compiler import compile_llama_swap_config
from chassis.worker.supervisor import (
    WorkerSpecFile,
    run_supervised_worker,
    spawn_ephemeral_worker,
)


@dataclass
class CanaryCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class CanaryReport:
    target: str
    passed: bool
    checks: list[CanaryCheck] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _wait_http_ok(url: str, *, headers: dict[str, str] | None = None, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(headers=headers or {}, timeout=1.5) as client:
        while time.monotonic() < deadline:
            try:
                r = await client.get(url)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            await asyncio.sleep(0.05)
    return False


async def run_engine_canary(
    *,
    workspace: Workspace,
    config: RunConfig,
    artifact: ModelArtifact,
    adapter: EngineAdapter,
    candidate_binary: Path,
    hw: HardwareProfile,
    recovery: RecoveryJournalManager,
    router_client: RouterClient | None = None,
    lease_manager: Any | None = None,
    baseline_decode_tps: float | None = None,
    template_path: Path | None = None,
    lora_paths: dict[int, Path] | None = None,
    nvml_backend: Any | None = None,
    prefer_systemd: bool = False,
) -> CanaryReport:
    """Boot a pause-isolated ephemeral worker on the staged engine binary and run all canary gates."""
    checks: list[CanaryCheck] = []
    metrics: dict[str, Any] = {}
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    stop_event = asyncio.Event()
    paused_router = False
    paused_target_config = False
    internal_lease_id: str | None = None

    if lease_manager is not None:
        lease = await lease_manager.acquire(
            mode="router_exclusive",
            owner="chassis:update",
            target_config_id=config.config_id,
            ttl_seconds=600,
            restrict_router_auth=False,
        )
        if isinstance(lease, dict) and lease.get("lease_id"):
            internal_lease_id = str(lease["lease_id"])
        if router_client is not None:
            recovery.record_paused_configs([config.config_id])
            with contextlib.suppress(Exception):
                await router_client.pause_config(config.config_id)
                paused_target_config = True
            with contextlib.suppress(Exception):
                await router_client.unload_config(config.config_id)
    elif router_client is not None:
        recovery.record_paused_configs(["*"])
        with contextlib.suppress(Exception):
            await router_client.pause_all()
            paused_router = True
        with contextlib.suppress(Exception):
            await router_client.unload_all()

    if nvml_backend is None:
        spec = WorkerSpecFile(
            config=config,
            artifact=artifact,
            binary_path=str(candidate_binary),
            template_path=str(template_path) if template_path else None,
            lora_paths={str(k): str(v) for k, v in (lora_paths or {}).items()},
            prefer_systemd=prefer_systemd,
        )

        async def _run_subproc_canary() -> None:
            async with spawn_ephemeral_worker(
                spec,
                port=port,
                chassis_home=workspace.root,
            ) as proc:
                stop_wait = asyncio.create_task(stop_event.wait())
                proc_wait = asyncio.create_task(proc.wait())
                try:
                    await asyncio.wait(
                        {stop_wait, proc_wait},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    stop_wait.cancel()
                    proc_wait.cancel()

        worker_task = asyncio.create_task(_run_subproc_canary())
    else:
        worker_task = asyncio.create_task(
            run_supervised_worker(
                workspace=workspace,
                config=config,
                artifact=artifact,
                adapter=adapter,
                binary_path=candidate_binary,
                port=port,
                hw=hw,
                template_path=template_path,
                lora_paths=lora_paths,
                prefer_systemd=prefer_systemd,
                nvml_backend=nvml_backend,
                external_stop_event=stop_event,
            )
        )

    try:
        # 1. Health check
        startup_timeout = float(getattr(adapter, "startup_timeout_s", 30.0))
        healthy = await _wait_http_ok(f"{base_url}{adapter.check_endpoint}", timeout_s=startup_timeout)
        checks.append(
            CanaryCheck(
                name="health_endpoint",
                passed=healthy,
                detail=f"GET {adapter.check_endpoint} -> {'200 OK' if healthy else 'timeout/error'}",
            )
        )
        if not healthy:
            return CanaryReport(target=f"{adapter.family}:{adapter.variant}", passed=False, checks=checks)

        # 2. OpenAI SSE streaming + quick throughput measurement
        request_model = adapter.upstream_model_name(config, artifact) or config.config_id
        sample_output = ""
        try:
            prompt = build_corpus_prompt(256, seed=101, nonce=uuid.uuid4().hex[:8])
            sse_res = await measure_sse_completion(
                base_url=base_url,
                model=request_model,
                prompt=prompt,
                max_tokens=48,
                estimated_prompt_tokens=256,
                adapter=adapter,
            )
            sample_output = sse_res.output_text
            openai_ok = sse_res.generated_tokens > 0 and bool(
                sse_res.output_text or sse_res.reasoning_text
            )
            checks.append(
                CanaryCheck(
                    name="openai_sse_stream",
                    passed=openai_ok,
                    detail=f"decode={sse_res.client_decode_tps} tok/s, ttft={sse_res.client_ttft_ms} ms",
                )
            )
            metrics["client_decode_tps"] = sse_res.client_decode_tps
            metrics["client_effective_prefill_tps"] = sse_res.client_effective_prefill_tps
            metrics["client_ttft_ms"] = sse_res.client_ttft_ms

            if baseline_decode_tps and baseline_decode_tps > 0:
                delta_pct = round(
                    ((sse_res.client_decode_tps - baseline_decode_tps) / baseline_decode_tps)
                    * 100.0,
                    2,
                )
                metrics["decode_tps_delta_pct"] = delta_pct
        except Exception as exc:
            checks.append(CanaryCheck(name="openai_sse_stream", passed=False, detail=str(exc)))

        # 3. Anthropic `/v1/messages` SSE streaming (where adapter supports anthropic protocol)
        if "anthropic" in adapter.protocols:
            anth_ok = False
            anth_detail = ""
            try:
                async with (
                    httpx.AsyncClient(
                        base_url=base_url,
                        headers={"anthropic-version": "2023-06-01"},
                        timeout=15.0,
                    ) as client,
                    client.stream(
                        "POST",
                        "/v1/messages",
                        json={
                            "model": request_model,
                            "max_tokens": 16,
                            "stream": True,
                            "messages": [{"role": "user", "content": "Say ok"}],
                        },
                    ) as resp,
                ):
                    body_lines = [line async for line in resp.aiter_lines() if line.strip()]
                    anth_ok = resp.status_code == 200 and any("data:" in ln for ln in body_lines)
                    anth_detail = f"HTTP {resp.status_code}, frames={len(body_lines)}"
            except Exception as exc:
                anth_detail = str(exc)
            checks.append(CanaryCheck(name="anthropic_messages_sse", passed=anth_ok, detail=anth_detail))

        # 4. Prompt-cache warm + restore probe
        try:
            fixed_prompt = build_corpus_prompt(256, seed=202, nonce="canary-cache")
            await measure_sse_completion(
                base_url=base_url,
                model=request_model,
                prompt=fixed_prompt,
                max_tokens=16,
                estimated_prompt_tokens=256,
                adapter=adapter,
            )
            restore_res = await measure_sse_completion(
                base_url=base_url,
                model=request_model,
                prompt=fixed_prompt,
                max_tokens=16,
                estimated_prompt_tokens=256,
                adapter=adapter,
            )
            checks.append(
                CanaryCheck(
                    name="prefix_cache_restore",
                    passed=restore_res.generated_tokens > 0,
                    detail=f"restore_ttft={restore_res.client_ttft_ms} ms",
                )
            )
        except Exception as exc:
            checks.append(CanaryCheck(name="prefix_cache_restore", passed=False, detail=str(exc)))

        # 5. 1-second output-sanity gate
        try:
            sanity = await run_sanity_gate(
                base_url=base_url,
                model=request_model,
                sample_output=sample_output,
                config=config,
            )
            checks.append(
                CanaryCheck(
                    name="output_sanity_gate",
                    passed=sanity.passed,
                    detail=f"json={sanity.json_ok}, factual={sanity.factual_ok}, rep={sanity.repetition_ok}",
                )
            )
        except Exception as exc:
            checks.append(CanaryCheck(name="output_sanity_gate", passed=False, detail=str(exc)))
    finally:
        stop_event.set()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(worker_task, timeout=20.0)
        if internal_lease_id is not None and lease_manager is not None:
            with contextlib.suppress(Exception):
                await lease_manager.release(internal_lease_id, reason="canary_complete")
        if paused_target_config and router_client is not None:
            with contextlib.suppress(Exception):
                await router_client.resume_config(config.config_id)
            recovery.clear_paused_configs([config.config_id])
        if paused_router and router_client is not None:
            with contextlib.suppress(Exception):
                await router_client.resume_all()
            recovery.clear_paused_configs(["*"])

    all_passed = all(c.passed for c in checks)
    return CanaryReport(
        target=f"{adapter.family}:{adapter.variant}",
        passed=all_passed,
        checks=checks,
        metrics=metrics,
    )


async def run_router_canary(
    *,
    workspace: Workspace,
    candidate_router_bin: Path,
    hw: HardwareProfile,
) -> CanaryReport:
    """Spawn an ephemeral staged `llama-swap` on a free loopback port and verify all router contracts."""
    checks: list[CanaryCheck] = []
    canary_dir = workspace.runtime_dir / f"router_canary_{uuid.uuid4().hex[:8]}"
    canary_ws = Workspace(canary_dir)
    canary_ws.ensure_layout()

    canary_port = _free_port()
    base_url = f"http://127.0.0.1:{canary_port}"
    canary_token = f"chs_canary_{uuid.uuid4().hex[:12]}"

    secrets = SecretsStore(canary_ws)
    secrets.write_auth_keys([hash_api_key(canary_token)])

    config = RunConfig(
        config_id="canary-config",
        status="ready",
        expose_in_api=False,
        artifact_id="sha256:canary",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool=hw.gpus[0].pool if hw.gpus else "gpu0",
                    pci_bus_id=hw.gpus[0].pci_bus_id if hw.gpus else "0000:01:00.0",
                    gpu_uuid=hw.gpus[0].gpu_uuid if hw.gpus else "GPU-canary",
                )
            ],
            calibrated_capacities_mib={hw.gpus[0].pool if hw.gpus else "gpu0": 8192},
        ),
        runtime=ConfigRuntime(strip_params=["top_p"]),
    )
    hidden_config = RunConfig(
        config_id="hidden-config",
        status="ready",
        expose_in_api=False,
        artifact_id="sha256:canary-hidden",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool=hw.gpus[0].pool if hw.gpus else "gpu0",
                    pci_bus_id=hw.gpus[0].pci_bus_id if hw.gpus else "0000:01:00.0",
                    gpu_uuid=hw.gpus[0].gpu_uuid if hw.gpus else "GPU-canary",
                )
            ],
            calibrated_capacities_mib={hw.gpus[0].pool if hw.gpus else "gpu0": 8192},
        ),
        runtime=ConfigRuntime(strip_params=["top_p"]),
    )
    roles = RolesConfig(
        roles=[
            ApiRole(id="coding", label="Coding", config_id="canary-config"),
            ApiRole(id="chatting", label="Chatting", config_id="hidden-config"),
        ]
    )

    compiled = compile_llama_swap_config(
        workspace=canary_ws,
        hw=hw,
        configs=[config, hidden_config],
        roles=roles,
        auth_enabled=True,
    )
    # Write a tiny embedded HTTP echo backend so real llama-swap can spawn and proxy to it end-to-end
    echo_script = canary_dir / "canary_echo_backend.py"
    echo_script.write_text(
        (
            "import json, sys\n"
            "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
            "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
            "class H(BaseHTTPRequestHandler):\n"
            "    def log_message(self, *a): pass\n"
            "    def do_GET(self):\n"
            "        body = b'{\"status\":\"ok\"}'\n"
            "        self.send_response(200)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.send_header('Content-Length', str(len(body)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(body)\n"
            "    def do_POST(self):\n"
            "        n = int(self.headers.get('Content-Length', '0'))\n"
            "        raw = self.rfile.read(n)\n"
            "        try: payload = json.loads(raw.decode('utf-8'))\n"
            "        except Exception: payload = {}\n"
            "        resp = json.dumps({'id': 'canary-echo', 'rewritten_payload': payload, "
            "'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ok'}}]}).encode('utf-8')\n"
            "        self.send_response(200)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.send_header('Content-Length', str(len(resp)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(resp)\n"
            "ThreadingHTTPServer.allow_reuse_address = True\n"
            "ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()\n"
        ),
        encoding="utf-8",
    )
    # Inject embedded echo cmd + useModelName to verify upstream model rewriting contract
    compiled.config["models"]["canary-config"]["cmd"] = (
        f"{shlex.quote(sys.executable)} {shlex.quote(str(echo_script))} --port ${{PORT}}"
    )
    compiled.config["models"]["canary-config"]["checkEndpoint"] = "/health"
    compiled.config["models"]["canary-config"]["useModelName"] = "upstream-canary-name"
    import yaml

    canary_yaml = canary_ws.llama_swap_yaml
    canary_yaml.write_text(yaml.safe_dump(compiled.config, sort_keys=False), encoding="utf-8")

    # 1. Pre-flight -validate gate
    val_proc = subprocess.run(
        [str(candidate_router_bin), "-config", str(canary_yaml), "-validate"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    val_ok = val_proc.returncode == 0
    checks.append(
        CanaryCheck(
            name="config_validate",
            passed=val_ok,
            detail=(val_proc.stdout.strip() or val_proc.stderr.strip())[:200],
        )
    )
    if not val_ok:
        shutil.rmtree(canary_dir, ignore_errors=True)
        return CanaryReport(target="llama-swap", passed=False, checks=checks)

    proc = subprocess.Popen(
        [
            str(candidate_router_bin),
            "-config",
            str(canary_yaml),
            "-listen",
            f"127.0.0.1:{canary_port}",
            "-watch-config",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        auth_headers = {"Authorization": f"Bearer {canary_token}"}
        ready = await _wait_http_ok(f"{base_url}/v1/models", headers=auth_headers, timeout_s=10.0)
        checks.append(CanaryCheck(name="startup_ready", passed=ready, detail=f"port={canary_port}"))
        if not ready:
            return CanaryReport(target="llama-swap", passed=False, checks=checks)

        async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
            # 2. authFile enforcement (unauthenticated -> 401, valid Bearer -> 200)
            unauth = await client.get("/v1/models")
            authed = await client.get("/v1/models", headers=auth_headers)
            auth_ok = unauth.status_code == 401 and authed.status_code == 200
            checks.append(
                CanaryCheck(
                    name="auth_file_enforcement",
                    passed=auth_ok,
                    detail=f"unauth={unauth.status_code}, authed={authed.status_code}",
                )
            )

            # 3. /v1/models exposes only pinned API role IDs; unlisted raw configs are hidden
            model_ids = {m["id"] for m in authed.json().get("data", [])}
            visibility_ok = (
                {"coding", "chatting"}.issubset(model_ids)
                and "canary-config" not in model_ids
                and "hidden-config" not in model_ids
            )
            checks.append(
                CanaryCheck(
                    name="v1_models_role_visibility",
                    passed=visibility_ok,
                    detail=f"models={sorted(model_ids)}",
                )
            )

            # 4. Flat ApiRole routing + stripParams + useModelName (role -> config)
            r_role = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "coding", "top_p": 0.9, "messages": [{"role": "user", "content": "hi"}]},
            )
            body = r_role.json() if r_role.status_code == 200 else {}
            rewritten = body.get("rewritten_payload") or {}
            params_ok = (
                r_role.status_code == 200
                and "top_p" not in rewritten
                and rewritten.get("model") == "upstream-canary-name"
            )
            checks.append(
                CanaryCheck(
                    name="role_routing_strip_usemodelname",
                    passed=params_ok,
                    detail=f"status={r_role.status_code}, model={rewritten.get('model')}",
                )
            )

            # 6. Pause / resume contract
            r_pause = await client.post("/api/models/pause", headers=auth_headers)
            r_blocked = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "canary-config", "messages": [{"role": "user", "content": "hi"}]},
            )
            r_resume = await client.post("/api/models/resume", headers=auth_headers)
            r_after = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "canary-config", "messages": [{"role": "user", "content": "hi"}]},
            )
            pause_ok = (
                r_pause.status_code == 200
                and r_blocked.status_code == 503
                and r_resume.status_code == 200
                and r_after.status_code == 200
            )
            checks.append(
                CanaryCheck(
                    name="pause_resume_contract",
                    passed=pause_ok,
                    detail=f"paused_req={r_blocked.status_code}, resumed_req={r_after.status_code}",
                )
            )

            # 7. `/api/events` SSE streaming
            sse_ok = False
            try:
                async with client.stream("GET", "/api/events", headers=auth_headers) as sresp:
                    if sresp.status_code == 200:
                        async for line in sresp.aiter_lines():
                            if line.startswith("data:"):
                                sse_ok = True
                                break
            except Exception:
                sse_ok = False
            checks.append(CanaryCheck(name="api_events_sse", passed=sse_ok, detail=f"sse_received={sse_ok}"))
    finally:
        proc.terminate()
        with contextlib.suppress(Exception):
            proc.wait(timeout=3)
        if proc.poll() is None:
            proc.kill()
        shutil.rmtree(canary_dir, ignore_errors=True)

    return CanaryReport(
        target="llama-swap",
        passed=all(c.passed for c in checks),
        checks=checks,
    )
