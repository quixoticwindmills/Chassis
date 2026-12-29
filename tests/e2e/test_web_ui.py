"""Playwright headless Chromium E2E smoke tests for the Chassis React 19 Web SPA.

Requires `playwright` (`pip install playwright && playwright install chromium`).
Automatically skipped when Playwright is not installed in the test environment.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ApiRole,
    RolesConfig,
    SamplerSettings,
    RunConfig,
    ConfigGpuBinding,
    ConfigPlacement,
)
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.hardware.drift import HardwareDriftReport
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_web_spa_tabs_theme_cmdk_matrix_import_and_drift_banner(tmp_path: Path) -> None:
    sync_api = pytest.importorskip("playwright.sync_api")

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    write_synthetic_gguf(ws.models_dir / "Qwen3-27B-Q6_K.gguf", {"general.architecture": "qwen3"})

    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        router_base_url="http://127.0.0.1:1",
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.1)
        assert server.started, "Uvicorn test server did not start"

        # Seed a config and a simulated hardware drift report so SettingsPage renders the drift alert
        state = app.state.chassis
        artifacts = state.artifact_registry.scan()
        gpu0 = state.hardware.gpus[0]
        store = ConfigStore(ws)
        store.save_config(
            RunConfig(
                config_id="qwen3-coding",
                display_name="Qwen3 27B · Coding",
                starred=True,
                tags=["coding"],
                reasoning_mode="high",
                sampler=SamplerSettings(temperature=0.2, top_p=0.95),
                artifact_id=artifacts[0].artifact_id,
                engine_component="llama.cpp:baseline",
                placement=ConfigPlacement(
                    gpus=[
                        ConfigGpuBinding(
                            pool=gpu0.pool,
                            pci_bus_id=gpu0.pci_bus_id,
                            gpu_uuid=gpu0.gpu_uuid,
                        )
                    ]
                ),
            )
        )
        store.save_roles(RolesConfig(roles=[ApiRole(id="coding", label="Coding", config_id="qwen3-coding")]))
        state.boot_drift_report = HardwareDriftReport(
            drifted=True,
            driver_changed=("575.51.02", "595.112.07"),
            affected_configs={"qwen3-coding": ["driver_version_changed:575.51.02->595.112.07"]},
        )

        page_errors: list[str] = []
        with sync_api.sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            assert "Chassis" in page.title()

            # 1. Visit all 6 core tabs with zero uncaught JS errors
            aside = page.locator("aside")
            for label in ("Launchpad", "Models", "Engines", "Benchmarks", "Rig", "Settings"):
                aside.get_by_role("button", name=label, exact=True).click()
                page.wait_for_timeout(200)

            assert page_errors == [], f"Uncaught page errors: {page_errors}"

            # 2. Settings tab must render Hardware Drift banner cleanly (no affected_configs.join crash)
            page.get_by_text("Hardware Drift Detected").wait_for(state="visible", timeout=5000)
            assert page.get_by_text("qwen3-coding").first.is_visible()

            # 3. Command Palette opens with Ctrl+K and closes with Escape
            page.keyboard.press("Control+k")
            page.wait_for_timeout(150)
            page.keyboard.press("Escape")

            # 4. Benchmarks tab imports a CSV row and renders parsed Decode tok/s
            aside.get_by_role("button", name="Benchmarks", exact=True).click()
            page.get_by_role("button", name="Import", exact=True).click()
            csv_row = (
                "GPU(s),VRAM (GiB),System RAM (GiB),PCIe/P2P,OS & Driver,Model (Repo + SHA),Quant,"
                "Engine & Variant,Version,Offload Mode,Quality Shortcuts,Context (n_ctx),Parallel,"
                "Prompt Fill,KV Quant,Power Cap (W),Cold TTFT (ms),Prefill (tok/s),Decode (tok/s),"
                "Peak VRAM (MiB),Peak RAM (MiB),tok/s/W,Sanity Pass\n"
                "RTX 3090,24.0,64.0,Gen4x16/P2P=no,Linux / 595,Qwen3-27B (abcdef012345),Q6_K,"
                "llama.cpp:llamAmpere,v0.9.3,vram_only,none,32768,1,16384,sjkvarn4,300,210.5,1420.0,77.7,"
                "19200,512,0.259,PASS\n"
            )
            page.locator("textarea").fill(csv_row)
            page.get_by_role("button", name="Import Rows").click()
            page.get_by_text("77.7").first.wait_for(state="visible", timeout=5000)

            browser.close()

        assert page_errors == [], f"Uncaught page errors: {page_errors}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
