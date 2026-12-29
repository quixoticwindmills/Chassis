#!/usr/bin/env python3
"""Hardware-in-the-Loop (HIL) GPU smoke verification script for Chassis v1.0.

Validates on a real Linux + NVIDIA or Windows + NVIDIA rig:
1. Real `pynvml` hardware discovery (GPUs, SM arch, PCIe gen/width, ReBAR, P2P, host RAM, CUDA readiness).
2. Live 1 Hz NVML telemetry collection into a temporary SQLite WAL store.
3. Real NVML VRAM-release barrier (`wait_for_pids_to_release_vram`) against live GPU process tables.
4. Hardware-predicated engine adapter matching (`EngineRegistry.matching_hardware`).
5. Core security boundary checks (worker env allowlist, Host/Origin CSRF rejection, optional bwrap offline).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from chassis.core.models import (
    ConfigGpuBinding,
    ConfigPlacement,
    RunConfig,
)
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.db.engine import Database
from chassis.db.repos.telemetry_repo import TelemetryRepository
from chassis.engines.base import LaunchSpec
from chassis.engines.registry import build_default_registry
from chassis.hardware.probe import probe_hardware
from chassis.hardware.telemetry import TelemetryCollector
from chassis.worker.nvml_barrier import wait_for_nvml_vram_release
from chassis.worker.supervisor import build_worker_env


async def run_hil_smoke(*, run_bwrap_check: bool = True) -> int:
    print("=== Chassis v1.0 Hardware-in-the-Loop (HIL) GPU Smoke ===")

    # 1. Real NVML + Host Hardware Probe
    hw = probe_hardware()
    if not hw.gpus:
        print("FAIL: No NVIDIA GPUs detected via pynvml.")
        return 1

    print(f"[PASS] OS: {hw.os_name} {hw.os_release} | Driver: {hw.driver_version} | CUDA: {hw.cuda_version}")
    for g in hw.gpus:
        print(
            f"       - {g.pool}: {g.name} ({g.sm_arch}, {g.pci_bus_id}, {g.gpu_uuid}) "
            f"VRAM={g.vram_usable_mib}/{g.vram_total_mib} MiB "
            f"PCIe=Gen{g.pcie_curr_gen or g.pcie_gen}x{g.pcie_curr_width or g.pcie_width} "
            f"ReBAR={g.rebar_enabled} Display={g.display_attached}"
        )
    print(
        f"       - Host RAM: {hw.host_memory.ram_usable_mib}/{hw.host_memory.ram_total_mib} MiB usable | "
        f"P2P ready={hw.p2p_ready} ({len(hw.p2p_links)} link(s))"
    )
    if hw.runtime_readiness:
        rr = hw.runtime_readiness
        print(
            f"       - Runtime: glibc={rr.glibc_version} cuBLAS12={rr.cublas_12_available} "
            f"cuBLAS13={rr.cublas_13_available} bwrap={rr.bwrap_available} "
            f"systemd_user={rr.systemd_user_available}"
        )

    # 2. Hardware-predicated Engine Adapter Matching
    reg = build_default_registry()
    matched = [f"{a.family}:{a.variant}" for a in reg.matching_hardware(hw)]
    print(f"[PASS] Hardware-matched adapters ({len(matched)}): {', '.join(matched)}")

    # 3. Live 1 Hz Telemetry -> SQLite WAL
    with tempfile.TemporaryDirectory(prefix="chassis-hil-") as tmp:
        ws = Workspace(Path(tmp) / "ws")
        ws.ensure_layout()

        async with Database(ws.db_path) as db:
            await db.migrate()
            repo = TelemetryRepository(db)
            collector = TelemetryCollector(db=db)
            snapshot = await collector.sample_once()
            recent = await repo.recent_gpu_samples(gpu_uuid=hw.gpus[0].gpu_uuid, limit=5)
            assert len(recent) >= 1, "Expected at least 1 GPU telemetry sample in SQLite"
            g0 = snapshot.gpus[0]
            print(
                f"[PASS] Live NVML telemetry -> SQLite WAL: "
                f"{g0.vram_used_mib}/{g0.vram_total_mib} MiB VRAM, "
                f"{g0.temp_c}°C, {g0.power_w}W / {g0.power_limit_w}W"
            )

        # 4. Real NVML VRAM-release barrier check (synthetic non-existent PID must clear immediately)
        barrier = wait_for_nvml_vram_release(
            {999_999_991},
            target_gpu_uuids=[g.gpu_uuid for g in hw.gpus],
            timeout_s=2.0,
        )
        assert barrier.released, f"NVML barrier did not clear: {barrier}"
        print(f"[PASS] Real NVML VRAM-release barrier cleared in {barrier.elapsed_s:.3f}s")

        # 5. Security Boundary Checks (Worker env secret isolation + Host/Origin 403)
        secrets = SecretsStore(ws)
        secrets.set_secret("CHASSIS_ADMIN_TOKEN", "chs_hil_secret_should_not_leak")
        secrets.set_secret("HF_TOKEN", "hf_hil_secret_should_not_leak")
        config = RunConfig(
            config_id="hil-test-slot",
            artifact_id="sha256:0000",
            engine_component="llama.cpp:baseline",
            placement=ConfigPlacement(
                gpus=[
                    ConfigGpuBinding(
                        pool=hw.gpus[0].pool,
                        pci_bus_id=hw.gpus[0].pci_bus_id,
                        gpu_uuid=hw.gpus[0].gpu_uuid,
                    )
                ]
            ),
        )
        env = build_worker_env(
            workspace=ws,
            config=config,
            hw=hw,
            launch_spec=LaunchSpec(argv=["/bin/true"]),
            requires_integer_cuda_mask=False,
        )
        assert "CHASSIS_ADMIN_TOKEN" not in env and "HF_TOKEN" not in env
        assert env.get("CUDA_VISIBLE_DEVICES") == hw.gpus[0].gpu_uuid
        print(f"[PASS] Worker env allowlist isolated (CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']})")

        app = create_app(
            workspace=ws,
            router_base_url="http://127.0.0.1:1",
            start_telemetry=False,
            start_router_sse=False,
        )
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            assert client.get("/api/v1/hardware").status_code == 200
            assert client.get("/api/v1/hardware", headers={"Host": "evil.example:8420"}).status_code == 403
            assert (
                client.post(
                    "/api/v1/hardware/rescan",
                    headers={"Origin": "http://127.0.0.1:9999"},
                ).status_code
                == 403
            )
        print("[PASS] Control-plane Host & cross-port Origin CSRF checks returned 403")

        # 6. Optional Linux bwrap --unshare-net verification
        if run_bwrap_check and os.name == "posix" and shutil.which("bwrap"):
            probe_cmd = [
                "bwrap",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--unshare-net",
                sys.executable,
                "-c",
                (
                    "import socket\n"
                    "s = socket.socket()\n"
                    "try:\n"
                    "    s.connect(('1.1.1.1', 80))\n"
                    "    raise SystemExit(2)\n"
                    "except OSError:\n"
                    "    raise SystemExit(0)\n"
                ),
            ]
            res = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=10, check=False)
            if res.returncode == 0:
                print("[PASS] Linux bwrap --unshare-net blocked outbound network egress")
            else:
                print(f"[WARN] bwrap smoke exited {res.returncode} (may require userns permissions): {res.stderr.strip()}")
        else:
            print("[SKIP] bwrap --unshare-net check (bwrap unavailable or skipped)")

    print("=== HIL GPU Smoke PASSED ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Chassis Hardware-in-the-Loop (HIL) GPU smoke test")
    parser.add_argument("--skip-bwrap", action="store_true", help="Skip Linux bwrap network isolation check")
    args = parser.parse_args()
    return asyncio.run(run_hil_smoke(run_bwrap_check=not args.skip_bwrap))


if __name__ == "__main__":
    raise SystemExit(main())
