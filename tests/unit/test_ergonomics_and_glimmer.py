"""Unit tests for glimmer-turbo manifest, declarative env precedence, doctor stderr, and CLI inspection commands."""

from __future__ import annotations

import json
import sqlite3
import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chassis.cli.main import app
from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    ModelArtifact,
    RunConfig,
    ConfigPlacement,
    ConfigRuntime,
)
from chassis.engines.declarative import DeclarativeEngineAdapter
from chassis.engines.manifest import EngineManifest
from chassis.engines.registry import build_registry


def _hw_3090() -> HardwareProfile:
    return HardwareProfile(
        os_name="linux",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="NVIDIA GeForce RTX 3090",
                gpu_uuid="GPU-test-3090",
                pci_bus_id="0000:0a:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=24000,
            )
        ],
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
    )


def test_override_map_beats_static_launch_env(tmp_path: Path) -> None:
    manifest = EngineManifest.model_validate(
        {
            "id": "llama.cpp:env-test",
            "launch": {
                "base_args": ["--port", "{{port}}"],
                "env": {"MY_FLAG": "1", "KEEP_DEFAULT": "yes"},
                "override_map": {
                    "my_flag": {
                        "env_true": {"MY_FLAG": "1"},
                        "env_false": {"MY_FLAG": "0"},
                    }
                },
            },
        }
    )
    adapter = DeclarativeEngineAdapter(manifest)
    art_path = tmp_path / "model.gguf"
    art_path.write_bytes(b"GGUF")
    art = ModelArtifact(
        artifact_id="sha256:test",
        name="model",
        format="gguf",
        path=str(art_path),
        size_bytes=4,
    )
    slot = RunConfig(
        config_id="s1",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:env-test",
        placement=ConfigPlacement(gpus=[]),
        runtime=ConfigRuntime(engine_config_overrides={"my_flag": False}),
    )
    spec = adapter.build_launch_spec(
        config=slot,
        artifact=art,
        binary_path=tmp_path / "bin",
        hw=_hw_3090(),
        port=18080,
        synth_dir=tmp_path / "synth",
        template_path=None,
        lora_paths=[],
    )
    assert spec.env_overrides["MY_FLAG"] == "0"
    assert spec.env_overrides["KEEP_DEFAULT"] == "yes"


@pytest.mark.asyncio
async def test_doctor_surfaces_help_probe_stderr(tmp_path: Path) -> None:
    reg = build_registry()
    adapter = reg.get("llama.cpp:glimmer-turbo")
    broken_bin = tmp_path / "llama-server"
    broken_bin.write_text(
        "#!/bin/sh\n"
        "echo 'error while loading shared libraries: libcudart.so.12: cannot open shared object file' >&2\n"
        "exit 127\n",
        encoding="utf-8",
    )
    broken_bin.chmod(broken_bin.stat().st_mode | stat.S_IXUSR)
    res = await adapter.doctor(broken_bin, _hw_3090())
    assert res.healthy is False
    probe_check = next(c for c in res.checks if c.name == "cli_help_probe")
    assert probe_check.passed is False
    assert "exit=127" in probe_check.message
    assert "libcudart.so.12" in probe_check.message


def test_bench_show_and_compare_cli(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "db" / "chassis.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE benchmark_runs (run_id TEXT PRIMARY KEY, config_id TEXT, mode TEXT, status TEXT);
        CREATE TABLE benchmark_trials (
            trial_id TEXT PRIMARY KEY, run_id TEXT, seq INTEGER, status TEXT,
            prompt_fill_tokens INTEGER, client_decode_tps REAL, engine_decode_tps REAL,
            client_effective_prefill_tps REAL, client_ttft_ms REAL, toks_per_watt REAL,
            host_peak_rss_mib INTEGER, sanity_passed INTEGER
        );
        CREATE TABLE benchmark_gpu_metrics (trial_id TEXT, peak_vram_mib INTEGER);
        INSERT INTO benchmark_runs VALUES ('run-a', 'slot-a', 'target_ctx', 'completed');
        INSERT INTO benchmark_runs VALUES ('run-b', 'slot-b', 'target_ctx', 'completed');
        INSERT INTO benchmark_trials VALUES ('t-a1', 'run-a', 1, 'passed', 26214, 58.0, 56.0, 1000.0, 20000.0, 0.25, 1700, 0);
        INSERT INTO benchmark_trials VALUES ('t-b1', 'run-b', 1, 'passed', 26214, 129.0, 119.0, 1360.0, 15600.0, 0.58, 700, 1);
        INSERT INTO benchmark_gpu_metrics VALUES ('t-a1', 15000);
        INSERT INTO benchmark_gpu_metrics VALUES ('t-b1', 17700);
        """
    )
    conn.commit()
    conn.close()

    runner = CliRunner()
    res_show = runner.invoke(app, ["bench", "show", "run-b", "--chassis-home", str(tmp_path)])
    assert res_show.exit_code == 0, res_show.output
    assert "129.00" in res_show.output
    assert "PASS" in res_show.output

    res_cmp = runner.invoke(app, ["bench", "compare", "run-a", "run-b", "--chassis-home", str(tmp_path), "--json"])
    assert res_cmp.exit_code == 0, res_cmp.output
    payload = json.loads(res_cmp.output)
    assert payload["comparisons"][0]["decode_delta_pct"] == 122.4
    assert payload["comparisons"][0]["vram_delta_mib"] == 2700
